// SPDX-License-Identifier: Apache-2.0
// CUDA's FP16 functions for one number and for a pair, from cuda_fp16.h: conversions, whole numbers, packing, arithmetic, curves, comparisons, maximum and minimum.
// Outside API 1: a file has them when it includes this header. Subnormals stay. All but __float2half and the _rn from FP32, which are API 1's __float2half_rn,
// is worked out in integers, so the rounding of the host has no part in it. hrsqrt, the logarithms, the exponentials, hsin, hcos and htanh go through the
// host's FP64 functions and are rounded in integers.
//
// The shuffles of FP16 come with emu/nvcc.h.
// `half` is the struct of API 1: write __float2half(1.5f), not half(1.5f). With CUDA_EMU_ENABLE_HALF_CLASSES it is CUDA's class, and both are right.
#ifndef CUDA_EMULATOR_HALF_H
#define CUDA_EMULATOR_HALF_H

#include <math.h>

#include "cuda_fp16.h"
#ifdef CUDA_EMU_CORE_TYPES_ONLY
#include "cuda_core_types.h"
#else
#include "cuda_runtime.h"
#endif
#include "rounding.h"
#include "tanh_approx.h"

#ifndef CUDA_EMU_ENABLE_HALF_CLASSES
struct alignas(4) half2 {
  half x, y;  // x is the low half of a register
};
typedef half __half;
typedef half2 __half2;
#endif
#define CUDA_EMU_HAS_HALF2
#include "cache_hints.h"

namespace emu {
namespace half_detail {

using rounding::rd;
using rounding::rn;
using rounding::ru;
using rounding::rz;
struct F16 {
  typedef half Value;
  typedef half2 Pair;
  typedef uint16_t Bits;
  static constexpr int M = 10, E = 5;
  static constexpr Bits kNan = 0x7FFFu;
};
template <class F> constexpr uint16_t infinity = ((1 << F::E) - 1) << F::M;
template <class F> constexpr uint16_t unity = ((1 << (F::E - 1)) - 1) << F::M;

// T is half, or __nv_bfloat16 of include/cuda_bf16.h. Format<T> is F16 or BF16.
template <class T> struct Of;
template <> struct Of<half> { typedef F16 Format; };
template <class T> using Format = typename Of<T>::Format;
inline float wide(half a) { return __half2float(a); }

template <class T> inline bool nan(T a) { return (a.code & 0x7FFF) > infinity<Format<T>>; }
template <class T> inline T quiet(T a) { return nan(a) ? of_word<T>(0x7FFF) : a; }
template <class To, class F, rounding::Mode mode> inline typename To::Value narrow(typename F::Value v) {
  const rounding::Number a = rounding::number<F>(v);
  if (a.kind == rounding::Number::nan) {  // as on a GB10: one NaN from FP32 and from the other type of 16 bits, and from FP64 the sign and the first bits of the operand's, made quiet
    if (sizeof v != 8) return of_word<typename To::Value>(To::kNan);
    const uint64_t code = bits<uint64_t>(double(v));
    return of_word<typename To::Value>(uint16_t((code >> 63) << 15 | infinity<To> | 1 << (To::M - 1) | (code >> (52 - To::M) & ((1 << To::M) - 1))));
  }
  return a.kind == rounding::Number::infinite ? rounding::special<To>(a.negative, true) : rounding::rounded<To, mode>(a.negative, a.m, a.e);
}
// The exact answer rounded once, which is what a GB10 gives for every number of both types. FP64 is close enough on the way: tests/half has all of them.
template <class T> inline T settled(double v) { return v != v ? of_word<T>(0x7FFF) : narrow<Format<T>, rounding::F64, rn>(v); }
// What has a fraction is below 2^11 in FP16, and below 2^8 in BF16. The sign stays on a zero.
template <rounding::Mode mode, class T> inline T whole(T a) {
  typedef Format<T> F;
  if (nan(a) || (a.code & 0x7FFF) >= unity<F> + (F::M << F::M)) return quiet(a);
  return of_word<T>(uint16_t(rounding::from<F, int, mode>(rounding::integer<F, int, mode>(a)).code | (a.code & 0x8000)));
}
template <class T> inline T fma(T a, T b, T c) { return rounding::fma<Format<T>, rn>(a, b, c); }
// Less than 0 and a NaN are 0, more than 1 is 1.
template <class T> inline T unit(T a) { return nan(a) || a.code >> 15 ? of_word<T>(0) : a.code > unity<Format<T>> ? of_word<T>(unity<Format<T>>) : a; }
// Of two zeros the positive one is the larger. One NaN gives the other operand.
template <class T> inline int place(T a) { return a.code >> 15 ? -int(a.code & 0x7FFF) - 1 : a.code; }
template <class T> inline T larger(T a, T b) { return nan(a) ? quiet(b) : nan(b) || place(a) >= place(b) ? a : b; }
template <class T> inline T smaller(T a, T b) { return nan(a) ? quiet(b) : nan(b) || place(a) <= place(b) ? a : b; }
template <class T> inline T either(T a, T b, T r) { return nan(a) || nan(b) ? of_word<T>(0x7FFF) : r; }

inline uint32_t mask(bool x, bool y) { return (x ? 0xFFFFu : 0u) | (y ? 0xFFFF0000u : 0u); }
template <class F> inline typename F::Pair ones(uint32_t m) { return {of_word<typename F::Value>(m & unity<F>), of_word<typename F::Value>(m >> 16 & unity<F>)}; }

}  // namespace half_detail
}  // namespace emu

#define CUDA_EMU_FN(R, name, args, e)                          \
  static inline R name args {                                  \
    using namespace emu::half_detail;                          \
    return e;                                                  \
  }

// Packing
CUDA_EMU_FN(half2, make_half2, (half x, half y), (half2{x, y}))
CUDA_EMU_FN(half2, __halves2half2, (half a, half b), (half2{a, b}))
CUDA_EMU_FN(half2, __half2half2, (half a), (half2{a, a}))
CUDA_EMU_FN(half, __low2half, (half2 a), a.x)
CUDA_EMU_FN(half, __high2half, (half2 a), a.y)
CUDA_EMU_FN(half2, __low2half2, (half2 a), (half2{a.x, a.x}))
CUDA_EMU_FN(half2, __high2half2, (half2 a), (half2{a.y, a.y}))
CUDA_EMU_FN(half2, __lows2half2, (half2 a, half2 b), (half2{a.x, b.x}))
CUDA_EMU_FN(half2, __highs2half2, (half2 a, half2 b), (half2{a.y, b.y}))
CUDA_EMU_FN(short, __half_as_short, (half a), short(a.code))
CUDA_EMU_FN(half, __short_as_half, (short i), emu::of_word<half>(uint16_t(i)))

// Conversions
CUDA_EMU_FN(half, __float2half, (float v), __float2half_rn(v))
CUDA_EMU_FN(half, __float2half_rz, (float v), (narrow<F16, emu::rounding::F32, rz>(v)))
CUDA_EMU_FN(half, __float2half_ru, (float v), (narrow<F16, emu::rounding::F32, ru>(v)))
CUDA_EMU_FN(half, __float2half_rd, (float v), (narrow<F16, emu::rounding::F32, rd>(v)))
CUDA_EMU_FN(half, __double2half, (double v), (narrow<F16, emu::rounding::F64, rn>(v)))
CUDA_EMU_FN(half2, __float2half2_rn, (float v), __half2half2(__float2half_rn(v)))
CUDA_EMU_FN(half2, __floats2half2_rn, (float x, float y), (half2{__float2half_rn(x), __float2half_rn(y)}))
CUDA_EMU_FN(half2, __float22half2_rn, (float2 v), __floats2half2_rn(v.x, v.y))
CUDA_EMU_FN(float2, __half22float2, (half2 a), make_float2(__half2float(a.x), __half2float(a.y)))
CUDA_EMU_FN(signed char, __half2char_rz, (half a), (emu::rounding::integer<F16, signed char, rz>(a)))
CUDA_EMU_FN(unsigned char, __half2uchar_rz, (half a), (emu::rounding::integer<F16, unsigned char, rz>(a)))
#define CUDA_EMU_INTEGER(name, T, m)                                                                 \
  CUDA_EMU_FN(T, __half2##name##_##m, (half a), (emu::rounding::integer<F16, T, m>(a)))              \
  CUDA_EMU_FN(half, __##name##2half_##m, (T i), (emu::rounding::from<F16, T, m>(i)))
#define CUDA_EMU_INTEGERS(m)                                                                         \
  CUDA_EMU_INTEGER(int, int, m) CUDA_EMU_INTEGER(uint, unsigned int, m)                              \
  CUDA_EMU_INTEGER(short, short, m) CUDA_EMU_INTEGER(ushort, unsigned short, m)                      \
  CUDA_EMU_INTEGER(ll, long long, m) CUDA_EMU_INTEGER(ull, unsigned long long, m)
CUDA_EMU_INTEGERS(rn)
CUDA_EMU_INTEGERS(rz)
CUDA_EMU_INTEGERS(ru)
CUDA_EMU_INTEGERS(rd)
#undef CUDA_EMU_INTEGERS
#undef CUDA_EMU_INTEGER

#define CUDA_EMU_T half
#define CUDA_EMU_T2 half2
#define CUDA_EMU_F emu::half_detail::F16
#include "fp16_family.h"
#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
CUDA_EMU_FP16_MEMBERS(__half, half)
#endif

#undef CUDA_EMU_FN

#ifdef CUDA_EMU_ATOMICS
/* A GB10 adds as __hadd does, in both of its memories. Of a pair each half is an access by itself. */
#include "atomics.h"
static inline half atomicAdd(half* const address, const half val) {
  return emu::atomics::each<emu::atomics::DEVICE, half>("atomicAdd", address, val, [](half a, half b) { return __hadd(a, b); });
}
static inline half2 atomicAdd(half2* const address, const half2 val) {
  return emu::atomics::each<emu::atomics::DEVICE, half>("atomicAdd", address, val, [](half a, half b) { return __hadd(a, b); });
}
#endif

#endif
