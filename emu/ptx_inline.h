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

#ifdef CUDA_EMU_ATOMICS
#include "atomics.h"
#endif

namespace emu::ptx {

// q is one device register. Keep a single 16-byte operation even when the
// host needs libatomic. Intrinsic declarations remain in the atomics layer.
using Register128 = unsigned __int128;

template <class Reg, class T>
inline constexpr bool wide_operand = std::is_same_v<Reg, Register128> && std::is_same_v<T, __int128>;

// Copy the register bits, never perform an implicit numeric conversion.
// The only pointer constraint of this subset is "l" on a 64-bit host.
template <class Reg, class T>
inline Reg input(T x) {
  static_assert((std::is_integral_v<T> && std::is_unsigned_v<Reg>) ||
                (std::is_pointer_v<T> && std::is_same_v<Reg, uint64_t>) ||
                std::is_same_v<T, Reg> || wide_operand<Reg, T>, "inline PTX input constraint and type disagree");
  return bits<Reg>(x);
}

template <class T, class Reg>
inline void output(T& x, Reg value) {
  using V = std::remove_cv_t<T>;
  static_assert((std::is_integral_v<V> && std::is_unsigned_v<Reg>) ||
                std::is_same_v<V, Reg> || wide_operand<Reg, V>, "inline PTX output constraint and type disagree");
  x = bits<V>(value);
}

// Preserve an asm volatile even when the caller ignores the output. A memory
// clobber additionally bounds compiler motion on both sides of the statement.
template <class T>
inline void consume(T x) { __asm__ volatile("" : : "g"(x)); }
inline void clobber() { __asm__ volatile("" ::: "memory"); }

inline uint32_t half_pair(float hi, float lo) {
  return uint32_t(half_rn(hi)) << 16 | half_rn(lo);
}

inline uint16_t e4m3_pair(float hi, float lo) {
  return cvt_rn_satfinite_e4m3x2_f32(bits<uint32_t>(hi), bits<uint32_t>(lo));
}

// device_math.h exposes the CUDA name as an object-like macro. Preserve
// the caller's mapping, but keep the integer operation below qualified.
#pragma push_macro("rsqrt")
#undef rsqrt
// These forms use GB10's flush-to-zero operations on raw register bits.
template <unsigned Op>
inline float measured(float x) {
  static_assert(Op < 3);
  const uint32_t v = bits<uint32_t>(x);
  if constexpr (Op == 0) return bits<float>(approx_unit::ex2(v));
  if constexpr (Op == 1) return bits<float>(approx_unit::rcp(v));
  return bits<float>(approx_unit::inverse_root(v));
}

#pragma pop_macro("rsqrt")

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

// All cache operators below apply to ordinary, valid, aligned global
// objects. They do not model cache residency. Reject known address-space
// mistakes and check complete ranges without forming out-of-bounds pointers.
inline bool touches(uint64_t addr, unsigned bytes, const void* p, size_t count) {
  const uint64_t base = reinterpret_cast<uintptr_t>(p);
  return base && count && (addr < base ? base - addr < bytes : addr - base < count);
}

template <bool Write>
inline void global_address(uint64_t addr, unsigned bytes) {
  running_lane();
  if (!addr || addr % bytes != 0 || bytes - 1 > UINT64_MAX - addr)
    stop(Write ? "st.global: null or misaligned address" : "ld.global: null or misaligned address");
  if (touches(addr, bytes, B.sm, B.sm_cap))
    stop(Write ? "st.global: shared address" : "ld.global: shared address");
  if constexpr (Write) {
    if (touches(addr, bytes, B.weights, B.weight_bytes)) stop("st.global: store into read-only weights");
  }
}

template <class T, unsigned N, bool Weights>
inline Vector<T, N> load(uint64_t addr) {
  constexpr unsigned bytes = sizeof(T) * N;
  global_address<false>(addr, bytes);
  const void* p = reinterpret_cast<const void*>(addr);
  if constexpr (Weights) check_weight(p, bytes);
  Vector<T, N> result;
  memcpy(result.v, p, bytes);
  return result;
}

// Width is the instruction width of a single element in bytes. Widen
// individual values after loading, never the address range itself.
template <unsigned Width>
using Narrow = std::conditional_t<Width == 1, uint8_t, std::conditional_t<Width == 2, uint16_t, uint32_t>>;

template <class Reg, unsigned Width, unsigned N, bool Weights, bool Signed>
inline Vector<Reg, N> cache_load(uint64_t addr) {
  if constexpr (Width == sizeof(Reg)) {
    return load<Reg, N, Weights>(addr);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    const auto src = load<Narrow<Width>, N, Weights>(addr);
    Vector<Reg, N> result;
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = src.v[i];
      constexpr uint64_t sign = uint64_t(1) << (8 * Width - 1);
      result.v[i] = Reg(Signed ? (v ^ sign) - sign : v);
    }
    return result;
  }
}

template <unsigned Width, class Reg, unsigned N>
inline void cache_store(uint64_t addr, const Reg (&v)[N]) {
  global_address<true>(addr, Width * N);
  void* dst = reinterpret_cast<void*>(addr);
  if constexpr (Width == sizeof(Reg)) {
    memcpy(dst, v, sizeof(v));
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Narrow<Width> low[N];
    for (unsigned i = 0; i < N; ++i) low[i] = Narrow<Width>(v[i]);
    memcpy(dst, low, sizeof(low));
  }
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

inline Register128 pack128(uint64_t lo, uint64_t hi) { return (Register128(hi) << 64) | lo; }

inline Vector<uint64_t, 2> split128(Register128 v) {
  return {{uint64_t(v), uint64_t(v >> 64)}};
}

enum class AtomicSpace { generic, global, shared };

template <AtomicSpace Space, unsigned Scope, bool Compare>
inline Register128 update128(const char* opcode, uint64_t addr, Register128 value, Register128 next = 0) {
  static_assert(Scope <= 2);
  auto reject = [opcode](const char* reason) {
    char text[144];
    snprintf(text, sizeof(text), "%s: %s", opcode, reason);
    stop(text);
  };
#if defined(CUDA_EMU_ATOMICS) && !defined(CUDA_EMU_SHARED_RACES)
  if (!B.cur || B.cur->state != RUN) reject("outside a running lane");
  if constexpr (Space == AtomicSpace::shared) {
    const uint32_t offset = uint32_t(addr) - uint32_t(__cvta_generic_to_shared(B.sm));
    if (!B.sm || offset > B.sm_size || sizeof(Register128) > B.sm_size - offset)
      reject("outside the launch shared region");
    addr = uintptr_t(B.sm + offset);
  }
  if constexpr (Space == AtomicSpace::global) {
    if (touches(addr, sizeof(Register128), B.sm, B.sm_cap)) reject("shared address");
  }
  constexpr auto scope = Scope == 0 ? atomics::BLOCK : Scope == 1 ? atomics::DEVICE : atomics::SYSTEM;
  auto* p = reinterpret_cast<Register128*>(addr);
  if constexpr (Compare) return atomics::cas<scope>(opcode, p, value, next);
  return atomics::exch<scope>(opcode, p, value);
#else
  (void)addr;
  (void)value;
  (void)next;
#ifdef CUDA_EMU_SHARED_RACES
  reject("128-bit atomics unavailable with race instrumentation");
#else
  reject("requires CUDA_EMU_ATOMICS");
#endif
  __builtin_unreachable();
#endif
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
