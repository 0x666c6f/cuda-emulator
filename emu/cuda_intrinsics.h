// SPDX-License-Identifier: Apache-2.0
// Opt in by including this header. Standard CUDA scalar, SIMD, math, vector and
// warp-collective helpers outside API 1.
#ifndef CUDA_EMU_CUDA_INTRINSICS_H
#define CUDA_EMU_CUDA_INTRINSICS_H

#include "cuda_builtins.h"

/* ---- vector types and constructors ---------------------------------------------------------------------- */

struct int2 { int32_t x, y; };
struct alignas(16) int4 { int32_t x, y, z, w; };
static_assert(sizeof(int2) == 8 && alignof(int2) == 4, "int2 layout");
static_assert(sizeof(int4) == 16 && alignof(int4) == 16, "int4 layout");

static inline int2 make_int2(int32_t x, int32_t y) { return {x, y}; }
static inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) { return {x, y, z, w}; }
static inline uint3 make_uint3(uint32_t x, uint32_t y, uint32_t z) { return {x, y, z}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#ifndef CUDA_EMU_MAKE_UINT4
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
#endif

/* ---- bit casts ------------------------------------------------------------------------------------------ */

static inline int __float_as_int(float v) { return emu::bits<int>(v); }
#ifndef CUDA_EMU_INT_AS_FLOAT
static inline float __int_as_float(int v) { return emu::bits<float>(v); }
#endif
static inline long long __double_as_longlong(double v) {
  static_assert(sizeof(long long) == 8 && sizeof(double) == 8, "64-bit double bit cast");
  return emu::bits<long long>(v);
}
#ifndef CUDA_EMU_LONGLONG_AS_DOUBLE
static inline double __longlong_as_double(long long v) {
  static_assert(sizeof(long long) == 8 && sizeof(double) == 8, "64-bit double bit cast");
  return emu::bits<double>(v);
}
#endif

/* ---- integer, SIMD and bit intrinsics ------------------------------------------------------------------- */

namespace emu {

inline uint32_t dp4a_impl(uint32_t a, uint32_t b, uint32_t c, bool signed_a, bool signed_b) {
  uint32_t sum = c;
  for (int i = 0; i < 4; ++i) {
    int va = static_cast<int>((a >> (8 * i)) & 0xFFu);
    int vb = static_cast<int>((b >> (8 * i)) & 0xFFu);
    if (signed_a && va >= 128) va -= 256;
    if (signed_b && vb >= 128) vb -= 256;
    sum += static_cast<uint32_t>(va * vb);
  }
  return sum;
}

inline int32_t dp4a_s8s8(uint32_t a, uint32_t b, int32_t c) {
  return static_cast<int32_t>(dp4a_impl(a, b, static_cast<uint32_t>(c), true, true));
}
inline int32_t dp4a_u8s8(uint32_t a, uint32_t b, int32_t c) {
  return static_cast<int32_t>(dp4a_impl(a, b, static_cast<uint32_t>(c), false, true));
}
inline int32_t dp4a_s8u8(uint32_t a, uint32_t b, int32_t c) {
  return static_cast<int32_t>(dp4a_impl(a, b, static_cast<uint32_t>(c), true, false));
}
inline uint32_t dp4a_u8u8(uint32_t a, uint32_t b, uint32_t c) {
  return dp4a_impl(a, b, c, false, false);
}

/* Exact IEEE-754 binary32 round-to-nearest-even square root (sqrt.rn.f32),
 * independent of the host floating-point rounding mode. */
inline float sqrt_rn(float x) {
  const uint32_t u = bits<uint32_t>(x);
  if (u == 0u || u == 0x80000000u) return x;
  if ((u & 0x80000000u) != 0u || (u & 0x7FFFFFFFu) > 0x7F800000u) return bits<float>(kNan);
  if (u == 0x7F800000u) return x;

  const uint32_t e_raw = u >> 23;
  int32_t exp2;
  uint32_t ma;
  if (e_raw != 0u) {
    exp2 = static_cast<int32_t>(e_raw) - 127;
    ma = (u & 0x7FFFFFu) | 0x800000u;
  } else {
    const int sh = __builtin_clz(u) - 8;
    exp2 = -126 - sh;
    ma = u << sh;
  }

  /* Shift ma in [2^23, 2^24-1] by 25 (even exp2) or 26 (odd exp2) so
   * q = floor(sqrt(n)) lies in [2^24, 2^25-1] and n is always even.
   * Because n is even, q can never satisfy q^2 == n when q is odd, so
   * an odd q strictly exceeds the halfway point and rounds up. */
  const uint32_t odd = static_cast<uint32_t>(exp2) & 1u;
  const int32_t eq = (exp2 - static_cast<int32_t>(odd)) / 2;
  const uint64_t n = static_cast<uint64_t>(ma) << (25u + odd);

  uint64_t lo = 1ull << 24, hi = (1ull << 25) - 1ull;
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo + 1ull) / 2ull;
    if (mid * mid <= n) lo = mid;
    else hi = mid - 1ull;
  }
  const uint32_t sig = static_cast<uint32_t>((lo >> 1) + (lo & 1ull));
  const uint32_t biased = static_cast<uint32_t>(eq + 127);
  return bits<float>(((biased - 1u) << 23) + sig);
}

enum ReduxOp { kReduxMaxS, kReduxMinS, kReduxAdd, kReduxMaxU, kReduxMinU, kReduxAnd, kReduxOr, kReduxXor };

template <ReduxOp Op>
inline void redux_warp(Lane* const l[32]) {
  uint32_t acc = l[0]->in[0];
  for (uint32_t i = 1; i < 32; ++i) {
    const uint32_t u = l[i]->in[0];
    if constexpr (Op == kReduxMaxS) {
      if (static_cast<int32_t>(u) > static_cast<int32_t>(acc)) acc = u;
    } else if constexpr (Op == kReduxMinS) {
      if (static_cast<int32_t>(u) < static_cast<int32_t>(acc)) acc = u;
    } else if constexpr (Op == kReduxAdd) {
      acc += u;
    } else if constexpr (Op == kReduxMaxU) {
      if (u > acc) acc = u;
    } else if constexpr (Op == kReduxMinU) {
      if (u < acc) acc = u;
    } else if constexpr (Op == kReduxAnd) {
      acc &= u;
    } else if constexpr (Op == kReduxOr) {
      acc |= u;
    } else {
      acc ^= u;
    }
  }
  for (uint32_t i = 0; i < 32; ++i) l[i]->out[0] = acc;
}

template <ReduxOp Op>
inline uint32_t redux_sync(uint32_t mask, uint32_t v) {
  if (!B.cur) stop("redux outside a running fiber");
  if (mask != 0xFFFFFFFFu) stop("a redux over part of a warp");
  return warp_op(redux_warp<Op>, &v, 1).out[0];
}

inline void sync_warp_checked(uint32_t mask = 0xFFFFFFFFu) {
  if (mask != 0xFFFFFFFFu) stop("__syncwarp over part of a warp");
  (void)warp_op(sync_warp, nullptr, 0);
}

}  // namespace emu

static inline int __dp4a(int a, int b, int c) {
  return emu::dp4a_s8s8(static_cast<uint32_t>(a), static_cast<uint32_t>(b), c);
}
static inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
  return emu::dp4a_u8u8(a, b, c);
}

static inline uint32_t __vsub4(uint32_t a, uint32_t b) {
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) r |= (((a >> (8 * i)) - (b >> (8 * i))) & 0xFFu) << (8 * i);
  return r;
}
static inline uint32_t __vadd4(uint32_t a, uint32_t b) {
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) r |= (((a >> (8 * i)) + (b >> (8 * i))) & 0xFFu) << (8 * i);
  return r;
}
static inline uint32_t __vabsdiffu4(uint32_t a, uint32_t b) {
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t x = (a >> (8 * i)) & 0xFFu;
    const uint32_t y = (b >> (8 * i)) & 0xFFu;
    r |= (x >= y ? x - y : y - x) << (8 * i);
  }
  return r;
}

static inline uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, uint32_t shift) {
  const uint32_t sh = shift & 31u;
  return sh == 0u ? lo : ((lo >> sh) | (hi << (32u - sh)));
}
static inline uint32_t __funnelshift_l(uint32_t lo, uint32_t hi, uint32_t shift) {
  const uint32_t sh = shift & 31u;
  return sh == 0u ? hi : ((hi << sh) | (lo >> (32u - sh)));
}

static inline int __ffs(int x) { return x == 0 ? 0 : __builtin_ctz(static_cast<uint32_t>(x)) + 1; }
static inline int __ffsll(long long x) {
  const uint64_t u = static_cast<uint64_t>(x);
  return u == 0u ? 0 : __builtin_ctzll(u) + 1;
}
static inline int __clzll(long long x) {
  const uint64_t u = static_cast<uint64_t>(x);
  return u == 0u ? 64 : __builtin_clzll(u);
}
static inline int __popcll(long long x) {
  return __builtin_popcountll(static_cast<uint64_t>(x));
}
static inline unsigned int __brev(unsigned int x) {
  uint32_t r = 0;
  for (int i = 0; i < 32; ++i) r |= ((x >> i) & 1u) << (31 - i);
  return r;
}
static inline unsigned long long __brevll(unsigned long long x) {
  uint64_t r = 0;
  for (int i = 0; i < 64; ++i) r |= ((x >> i) & 1ull) << (63 - i);
  return r;
}

/* ---- FP32 math intrinsics ------------------------------------------------------------------------------- */

static inline float __frcp_rn(float x) { return emu::div_rn(1.0f, x); }
/* Exact div.rn.f32; does not model the approximate device reciprocal/division error. */
static inline float __fdividef(float a, float b) { return emu::div_rn(a, b); }
static inline float __fsqrt_rn(float x) { return emu::sqrt_rn(x); }

/* ---- warp collectives (strict full-warp mask) ----------------------------------------------------------- */

static inline int __reduce_max_sync(uint32_t mask, int v) {
  return static_cast<int>(emu::redux_sync<emu::kReduxMaxS>(mask, static_cast<uint32_t>(v)));
}
static inline int __reduce_min_sync(uint32_t mask, int v) {
  return static_cast<int>(emu::redux_sync<emu::kReduxMinS>(mask, static_cast<uint32_t>(v)));
}
static inline int __reduce_add_sync(uint32_t mask, int v) {
  return static_cast<int>(emu::redux_sync<emu::kReduxAdd>(mask, static_cast<uint32_t>(v)));
}
static inline unsigned int __reduce_max_sync(uint32_t mask, unsigned int v) {
  return emu::redux_sync<emu::kReduxMaxU>(mask, v);
}
static inline unsigned int __reduce_min_sync(uint32_t mask, unsigned int v) {
  return emu::redux_sync<emu::kReduxMinU>(mask, v);
}
static inline unsigned int __reduce_add_sync(uint32_t mask, unsigned int v) {
  return emu::redux_sync<emu::kReduxAdd>(mask, v);
}
static inline unsigned int __reduce_and_sync(uint32_t mask, unsigned int v) {
  return emu::redux_sync<emu::kReduxAnd>(mask, v);
}
static inline unsigned int __reduce_or_sync(uint32_t mask, unsigned int v) {
  return emu::redux_sync<emu::kReduxOr>(mask, v);
}
static inline unsigned int __reduce_xor_sync(uint32_t mask, unsigned int v) {
  return emu::redux_sync<emu::kReduxXor>(mask, v);
}

static inline int __any_sync(uint32_t mask, int pred) {
  return __ballot_sync(mask, pred != 0) != 0u ? 1 : 0;
}
static inline int __all_sync(uint32_t mask, int pred) {
  return __ballot_sync(mask, pred != 0) == 0xFFFFFFFFu ? 1 : 0;
}

#ifdef CUDA_EMU_SYNCWARP_MASK
#undef __syncwarp
#define __syncwarp(...) emu::sync_warp_checked(__VA_ARGS__)
#endif

#ifdef CUDA_EMU_SHFL_SYNC4
#undef __shfl_xor_sync
#undef __shfl_up_sync
template <class T>
static inline T __shfl_xor_sync(uint32_t mask, T v, int lane_mask, int width = 32) {
  if (width != 32) emu::stop("a shuffle of another width than the warp");
  return emu::shuffle<0>(mask, v, static_cast<uint32_t>(lane_mask));
}
template <class T>
static inline T __shfl_up_sync(uint32_t mask, T v, unsigned int delta, int width = 32) {
  if (width != 32) emu::stop("a shuffle of another width than the warp");
  return emu::shuffle<1>(mask, v, delta);
}
#endif

#endif
