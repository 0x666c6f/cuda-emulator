// SPDX-License-Identifier: Apache-2.0
// Runtime support for tools/inline_ptx.py, outside API 1. Include via ptx_traps.h.
#ifndef CUDA_EMULATOR_PTX_INLINE_H
#define CUDA_EMULATOR_PTX_INLINE_H

#include "add_bf16x2.h"
#include "e2m1x2.h"
#include "e4m3x2.h"
#include "approx_unit.h"
#include "mma_gb10.h"
#include "mma_s8.h"
#include "sqrt_bf16_rn.h"

namespace emu::ptx {

// Copy the register bits, never perform an implicit numeric conversion.
// The only pointer constraint of this subset is "l" on a 64-bit host.
template <class Reg, class T>
inline Reg input(T x) {
  static_assert((std::is_integral_v<T> && std::is_unsigned_v<Reg>) ||
                (std::is_pointer_v<T> && std::is_same_v<Reg, uint64_t>) ||
                std::is_same_v<T, Reg>, "inline PTX input constraint and type disagree");
  return bits<Reg>(x);
}

template <class T, class Reg>
inline void output(T& x, Reg value) {
  using V = std::remove_cv_t<T>;
  static_assert((std::is_integral_v<V> && std::is_unsigned_v<Reg>) ||
                std::is_same_v<V, Reg>, "inline PTX output constraint and type disagree");
  x = bits<V>(value);
}

// Preserve an asm volatile even when the caller ignores the output. A memory
// clobber additionally bounds compiler motion on both sides of the statement.
template <class T>
inline void consume(T x) { __asm__ volatile("" : : "g"(x)); }
inline void clobber() { __asm__ volatile("" ::: "memory"); }

// PTX replay of two FP32-destination instructions at the underflow boundary.
// Their smallest alignment grid is 2^-158 on GB10. Reuse the tensor operation
// for the full warp. Only a zero C and *all* nonzero products below exponent
// -133 can see the grid floor. There are at most 32 products, each strictly
// below 4 * 2^-134, so this path cannot affect a normal result. A negative
// sum truncated to magnitude zero is +0, even when C was nonzero.
template <bool Scaled>
inline uint32_t tiny_product(Lane* const lanes[32], unsigned lane, unsigned j, uint32_t original) {
  constexpr unsigned pack = Scaled ? 4 : 2;
  const unsigned group = lane / 4, half = j / 2, col = 2 * (lane % 4) + j % 2;
  int scale = 0;
  if constexpr (Scaled) {
    const int a = int(lanes[4 * group + half]->in[10] & 255);
    const int b = int(lanes[4 * col]->in[11] & 255);
    scale = a + b - 254;
  }
  int64_t sum = 0;
  for (unsigned k = 0; k < 8 * pack; ++k) {
    const unsigned slot = k / pack % 4, word = k / (4 * pack);
    const auto decode = [k](uint32_t reg) {
      if constexpr (Scaled) return tensor::factor_e4m3((reg >> (8 * (k % 4))) & 255);
      else return tensor::factor<8, 7>((reg >> (16 * (k % 2))) & 65535);
    };
    const auto a = decode(lanes[4 * group + slot]->in[4 + 2 * word + half]);
    const auto b = decode(lanes[4 * col + slot]->in[8 + word]);
    const int product = a.mantissa * b.mantissa;
    if (!product) continue;
    const int e = a.exponent + b.exponent + scale;
    if (e >= -133) return original;
    sum += tensor::aligned<Scaled ? 6 : 14>(product, e, -133);
  }
  return bits<uint32_t>(tensor::cut(sum, -133));
}

template <bool Scaled>
inline void float_warp(Lane* const lanes[32]) {
  if constexpr (Scaled) mma_gb10::e4m3_warp<0, 0, 0, 0>(lanes);
  else mma_k16_warp<8, 7>(lanes);
  for (unsigned i = 0; i < 32; ++i) {
    for (unsigned j = 0; j < 4; ++j) {
      auto& raw = lanes[i]->out[j];
      if ((raw & 0x7f800000u) != 0) continue;
      if ((lanes[i]->in[j] & 0x7fffffffu) == 0) raw = tiny_product<Scaled>(lanes, i, j, raw);
      if (!(raw & 0x7fffffffu)) raw = 0;
    }
  }
}

template <bool Scaled>
inline void float_mma(float c[4], const uint32_t a[4], const uint32_t b[2],
                      uint32_t sa = 0, uint32_t sb = 0) {
  running_lane();
  uint32_t in[12];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  in[10] = sa;
  in[11] = sb;
  memcpy(c, warp_op(float_warp<Scaled>, in, Scaled ? 12 : 10).out, 16);
}

inline uint32_t half_pair(float hi, float lo) {
  return uint32_t(half_rn(hi)) << 16 | half_rn(lo);
}

inline uint16_t e4m3_pair(float hi, float lo) {
  return cvt_rn_satfinite_e4m3x2_f32(bits<uint32_t>(hi), bits<uint32_t>(lo));
}

// These forms use GB10's flush-to-zero operations on raw register bits.
template <unsigned Op>
inline float measured(float x) {
  static_assert(Op < 3);
  const uint32_t v = bits<uint32_t>(x);
  if constexpr (Op == 0) return bits<float>(approx_unit::ex2(v));
  if constexpr (Op == 1) return bits<float>(approx_unit::rcp(v));
  return bits<float>(approx_unit::rsqrt(v));
}

// Opaque b64 values captured on GB10 for createpolicy.fractional with 1.0.
// No model of L2 residency or of load latency.
constexpr uint64_t evict_first = 0x12f0000000000000ull;
constexpr uint64_t evict_last = 0x14f0000000000000ull;
inline void policy(uint64_t value) {
  if (value != evict_first && value != evict_last) stop("PTX L2::cache_hint: unsupported cache policy");
}

inline void prefetch(uint64_t addr) {
  running_lane();
  __builtin_prefetch(reinterpret_cast<const void*>(addr));
}

// run_grid is synchronous. The prerequisite is complete at grid entry, and
// the next grid cannot execute yet, even if marked eligible before grid exit.
inline void grid_dependency() {
  running_lane();
  clobber();
}

template <class T, unsigned N>
struct Vector { T v[N]; };

// Check complete ranges without forming out-of-bounds pointers.
inline bool touches(uint64_t addr, unsigned bytes, const void* p, size_t count) {
  const uint64_t base = reinterpret_cast<uintptr_t>(p);
  return base && count && (addr < base ? base - addr < bytes : addr - base < count);
}

template <class T, unsigned N, bool Weights>
inline Vector<T, N> load(uint64_t addr) {
  running_lane();
  constexpr unsigned bytes = sizeof(T) * N;
  if (!addr || addr % bytes != 0) stop("ld.global: null or misaligned address");
  if (touches(addr, bytes, B.sm, B.sm_cap)) stop("ld.global: shared address");
  const void* p = reinterpret_cast<const void*>(addr);
  if constexpr (Weights) check_weight(p, bytes);
  Vector<T, N> result;
  memcpy(result.v, p, bytes);
  return result;
}

// __cvta_generic_to_shared returns the host address. Production kernels
// keep its low word. Subtraction modulo 2^32 also works across a wrap.
// Check the offset before forming a pointer, even for an invalid address.
inline uint8_t* shared(uint32_t addr, uint32_t size) {
  const uint32_t offset = addr - uint32_t(uintptr_t(B.sm));
  if (!B.sm || offset > B.sm_size || size > B.sm_size - offset)
    stop("cp.async/ldmatrix: address outside the launch's shared memory");
  return B.sm + offset;
}

template <unsigned N>
inline Vector<uint32_t, N> matrix_load(uint32_t addr) {
  static_assert(N == 2 || N == 4);
  running_lane();
  Vector<uint32_t, N> result;
  if constexpr (N == 2) {
    // The upper half warp participates but supplies no row address.
    ldmatrix_x2(result.v, B.cur->tid.x % 32 < 16 ? shared(addr, 16) : B.sm);
  } else {
    ldmatrix_x4(result.v, shared(addr, 16));
  }
  return result;
}

template <unsigned N>
inline void copy(uint32_t dst, uint64_t src, uint32_t count = N) {
  static_assert(N == 4 || N == 8 || N == 16);
  running_lane();
  if (count > N) stop("cp.async: source size exceeds copy size");
  if (count && !src) stop("cp.async: null source");
  if (count && touches(src, count, B.sm, B.sm_cap)) stop("cp.async: shared source");
  alignas(16) static constexpr uint8_t zeros[16] = {};
  uint8_t* to = shared(dst, N);
  copy_async(to, count ? reinterpret_cast<const void*>(src) : zeros, N);
  // A partial copy is two disjoint pieces of the *same* pending group.
  // Never read beyond src-size, never keep a pointer to a lane's stack and
  // never publish the zero tail before wait_group. Preserve the core's
  // poison, alignment, race checks and store accounting for both pieces.
  if (count && count < N) {
    auto& pending = B.cur->copies;
    pending.back().bytes = count;
    pending.push_back({to + count, zeros, N - count, B.cur->group});
  }
}

inline void commit() {
  running_lane();
  copies_commit();
}

template <auto N>
inline void wait() {
  static_assert(std::is_integral_v<decltype(N)> && N >= 0 && N <= 7,
                "cp.async.wait_group: expected immediate 0..7");
  running_lane();
  copies_wait<int(N)>();
}

}  // namespace emu::ptx
#endif
