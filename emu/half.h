// SPDX-License-Identifier: Apache-2.0
// CUDA's FP16 functions for one number and for a pair, from cuda_fp16.h: conversions, whole numbers, packing, arithmetic, comparisons, maximum and minimum.
// Outside API 1: a file has them when it includes this header. Subnormals stay. All but __float2half and the _rn from FP32, which are API 1's __float2half_rn,
// is worked out in integers, so the rounding of the host has no part in it.
//
// Absent, so that a kernel with one does not compile: __hdiv and __h2div, square root, reciprocal, exponential, logarithm, sine, cosine and tanh, which a GPU
// approximates; loads and stores with a cache hint; shuffles of FP16. `half` stays the struct of API 1: write __float2half(1.5f), not half(1.5f).
#ifndef CUDA_EMULATOR_HALF_H
#define CUDA_EMULATOR_HALF_H

#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "rounding.h"

struct alignas(4) half2 {
  half x, y;  // x is the low half of a register
};
typedef half __half;
typedef half2 __half2;

namespace emu {
namespace half_detail {

using rounding::rd;
using rounding::rn;
using rounding::ru;
using rounding::rz;
struct F16 {
  typedef half Value;
  typedef uint16_t Bits;
  static constexpr int M = 10, E = 5;
  static constexpr Bits kNan = 0x7FFFu;
};

inline bool nan(half a) { return (a.code & 0x7FFF) > 0x7C00; }
inline half quiet(half a) { return nan(a) ? half{F16::kNan} : a; }
template <class F, rounding::Mode mode> inline half narrow(typename F::Value v) {
  const rounding::Number a = rounding::number<F>(v);
  if (a.kind == rounding::Number::nan) return {F16::kNan};
  return a.kind == rounding::Number::infinite ? rounding::special<F16>(a.negative, true) : rounding::rounded<F16, mode>(a.negative, a.m, a.e);
}
// A whole number of FP16 fits an int. The sign stays on a zero.
template <rounding::Mode mode> inline half whole(half a) {
  if ((a.code & 0x7FFF) >= 0x7C00) return quiet(a);
  return {uint16_t(rounding::from<F16, int, mode>(rounding::integer<F16, int, mode>(a)).code | (a.code & 0x8000))};
}
inline half fma(half a, half b, half c) { return rounding::fma<F16, rn>(a, b, c); }
// Less than 0 and a NaN are 0, more than 1 is 1.
inline half unit(half a) { return nan(a) || a.code >> 15 ? half{0} : a.code > 0x3C00 ? half{0x3C00} : a; }
// Of two zeros the positive one is the larger. One NaN gives the other operand.
inline int place(half a) { return a.code >> 15 ? -int(a.code & 0x7FFF) - 1 : a.code; }
inline half larger(half a, half b) { return nan(a) ? quiet(b) : nan(b) || place(a) >= place(b) ? a : b; }
inline half smaller(half a, half b) { return nan(a) ? quiet(b) : nan(b) || place(a) <= place(b) ? a : b; }
inline half either(half a, half b, half r) { return nan(a) || nan(b) ? half{F16::kNan} : r; }

inline uint32_t mask(bool x, bool y) { return (x ? 0xFFFFu : 0u) | (y ? 0xFFFF0000u : 0u); }
inline half2 ones(uint32_t m) { return {{uint16_t(m & 0x3C00u)}, {uint16_t(m >> 16 & 0x3C00u)}}; }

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
CUDA_EMU_FN(half2, __lowhigh2highlow, (half2 a), (half2{a.y, a.x}))
CUDA_EMU_FN(short, __half_as_short, (half a), short(a.code))
CUDA_EMU_FN(half, __short_as_half, (short i), (half{uint16_t(i)}))

// Conversions
CUDA_EMU_FN(half, __float2half, (float v), __float2half_rn(v))
CUDA_EMU_FN(half, __float2half_rz, (float v), (narrow<emu::rounding::F32, rz>(v)))
CUDA_EMU_FN(half, __float2half_ru, (float v), (narrow<emu::rounding::F32, ru>(v)))
CUDA_EMU_FN(half, __float2half_rd, (float v), (narrow<emu::rounding::F32, rd>(v)))
CUDA_EMU_FN(half, __double2half, (double v), (narrow<emu::rounding::F64, rn>(v)))
CUDA_EMU_FN(half2, __float2half2_rn, (float v), __half2half2(__float2half_rn(v)))
CUDA_EMU_FN(half2, __floats2half2_rn, (float x, float y), (half2{__float2half_rn(x), __float2half_rn(y)}))
CUDA_EMU_FN(half2, __float22half2_rn, (float2 v), __floats2half2_rn(v.x, v.y))
CUDA_EMU_FN(float, __low2float, (half2 a), __half2float(a.x))
CUDA_EMU_FN(float, __high2float, (half2 a), __half2float(a.y))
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

// For one number, and for each half of a pair: name, name of the pair's
#define CUDA_EMU_ONE(f, f2, e)                                 \
  CUDA_EMU_FN(half, f, (half a), e)                            \
  CUDA_EMU_FN(half2, f2, (half2 a), (half2{f(a.x), f(a.y)}))
#define CUDA_EMU_TWO(f, f2, e)                                 \
  CUDA_EMU_FN(half, f, (half a, half b), e)                    \
  CUDA_EMU_FN(half2, f2, (half2 a, half2 b), (half2{f(a.x, b.x), f(a.y, b.y)}))
#define CUDA_EMU_THREE(f, f2, e)                               \
  CUDA_EMU_FN(half, f, (half a, half b, half c), e)            \
  CUDA_EMU_FN(half2, f2, (half2 a, half2 b, half2 c), (half2{f(a.x, b.x, c.x), f(a.y, b.y, c.y)}))
CUDA_EMU_ONE(htrunc, h2trunc, whole<rz>(a))
CUDA_EMU_ONE(hceil, h2ceil, whole<ru>(a))
CUDA_EMU_ONE(hfloor, h2floor, whole<rd>(a))
CUDA_EMU_ONE(hrint, h2rint, whole<rn>(a))
CUDA_EMU_ONE(__hneg, __hneg2, quiet(half{uint16_t(a.code ^ 0x8000)}))
CUDA_EMU_ONE(__habs, __habs2, quiet(half{uint16_t(a.code & 0x7FFF)}))
CUDA_EMU_TWO(__hadd, __hadd2, (emu::rounding::add<F16, rn>(a, b)))
CUDA_EMU_TWO(__hsub, __hsub2, (emu::rounding::sub<F16, rn>(a, b)))
CUDA_EMU_TWO(__hmul, __hmul2, (emu::rounding::mul<F16, rn>(a, b)))
CUDA_EMU_TWO(__hadd_rn, __hadd2_rn, __hadd(a, b))
CUDA_EMU_TWO(__hsub_rn, __hsub2_rn, __hsub(a, b))
CUDA_EMU_TWO(__hmul_rn, __hmul2_rn, __hmul(a, b))
CUDA_EMU_TWO(__hadd_sat, __hadd2_sat, unit(__hadd(a, b)))
CUDA_EMU_TWO(__hsub_sat, __hsub2_sat, unit(__hsub(a, b)))
CUDA_EMU_TWO(__hmul_sat, __hmul2_sat, unit(__hmul(a, b)))
CUDA_EMU_TWO(__hmax, __hmax2, larger(a, b))
CUDA_EMU_TWO(__hmin, __hmin2, smaller(a, b))
CUDA_EMU_TWO(__hmax_nan, __hmax2_nan, either(a, b, larger(a, b)))
CUDA_EMU_TWO(__hmin_nan, __hmin2_nan, either(a, b, smaller(a, b)))
CUDA_EMU_THREE(__hfma, __hfma2, fma(a, b, c))
CUDA_EMU_THREE(__hfma_sat, __hfma2_sat, unit(fma(a, b, c)))
CUDA_EMU_THREE(__hfma_relu, __hfma2_relu, __hmax_nan(fma(a, b, c), half{0}))
// a times b plus c as complex numbers, x the real part, with four roundings
CUDA_EMU_FN(half2, __hcmadd, (half2 a, half2 b, half2 c), (half2{fma(__hneg(a.y), b.y, fma(a.x, b.x, c.x)), fma(a.y, b.x, fma(a.x, b.y, c.y))}))

// Comparisons: a bool; for each half 1 or 0; for each half all bits or none; and whether both halves are true. With a u at the end a NaN makes it true.
CUDA_EMU_FN(bool, __hisnan, (half a), nan(a))
CUDA_EMU_FN(half2, __hisnan2, (half2 a), ones(mask(nan(a.x), nan(a.y))))
CUDA_EMU_FN(int, __hisinf, (half a), a.code == 0x7C00 ? 1 : a.code == 0xFC00 ? -1 : 0)
#define CUDA_EMU_COMPARED(f, e)                                                                      \
  CUDA_EMU_FN(bool, __h##f, (half a, half b), e)                                                     \
  CUDA_EMU_FN(unsigned int, __h##f##2_mask, (half2 a, half2 b), mask(__h##f(a.x, b.x), __h##f(a.y, b.y))) \
  CUDA_EMU_FN(half2, __h##f##2, (half2 a, half2 b), ones(__h##f##2_mask(a, b)))                      \
  CUDA_EMU_FN(bool, __hb##f##2, (half2 a, half2 b), __h##f##2_mask(a, b) == 0xFFFFFFFFu)
#define CUDA_EMU_COMPARE(f, op)                                                                      \
  CUDA_EMU_COMPARED(f, !nan(a) && !nan(b) && __half2float(a) op __half2float(b))                     \
  CUDA_EMU_COMPARED(f##u, nan(a) || nan(b) || __half2float(a) op __half2float(b))
CUDA_EMU_COMPARE(eq, ==)
CUDA_EMU_COMPARE(ne, !=)
CUDA_EMU_COMPARE(le, <=)
CUDA_EMU_COMPARE(ge, >=)
CUDA_EMU_COMPARE(lt, <)
CUDA_EMU_COMPARE(gt, >)

#undef CUDA_EMU_COMPARE
#undef CUDA_EMU_COMPARED
#undef CUDA_EMU_THREE
#undef CUDA_EMU_TWO
#undef CUDA_EMU_ONE
#undef CUDA_EMU_INTEGERS
#undef CUDA_EMU_INTEGER
#undef CUDA_EMU_FN

// The operators of cuda_fp16.h but for division. Of a pair, == and the others ask for both halves.
#define CUDA_EMU_OPERATORS(T, n, one, eq, neu, lt, gt, le, ge)                      \
  static inline T operator+(const T& a, const T& b) { return __hadd##n(a, b); }     \
  static inline T operator-(const T& a, const T& b) { return __hsub##n(a, b); }     \
  static inline T operator*(const T& a, const T& b) { return __hmul##n(a, b); }     \
  static inline T& operator+=(T& a, const T& b) { return a = a + b; }               \
  static inline T& operator-=(T& a, const T& b) { return a = a - b; }               \
  static inline T& operator*=(T& a, const T& b) { return a = a * b; }               \
  static inline T operator+(const T& a) { return a; }                               \
  static inline T operator-(const T& a) { return __hneg##n(a); }                    \
  static inline T& operator++(T& a) { return a += one; }                            \
  static inline T& operator--(T& a) { return a -= one; }                            \
  static inline T operator++(T& a, int) { const T old = a; a += one; return old; }  \
  static inline T operator--(T& a, int) { const T old = a; a -= one; return old; }  \
  static inline bool operator==(const T& a, const T& b) { return eq(a, b); }        \
  static inline bool operator!=(const T& a, const T& b) { return neu(a, b); }       \
  static inline bool operator<(const T& a, const T& b) { return lt(a, b); }         \
  static inline bool operator>(const T& a, const T& b) { return gt(a, b); }         \
  static inline bool operator<=(const T& a, const T& b) { return le(a, b); }        \
  static inline bool operator>=(const T& a, const T& b) { return ge(a, b); }
CUDA_EMU_OPERATORS(half, , (half{0x3C00}), __heq, __hneu, __hlt, __hgt, __hle, __hge)
CUDA_EMU_OPERATORS(half2, 2, (half2{{0x3C00}, {0x3C00}}), __hbeq2, __hbneu2, __hblt2, __hbgt2, __hble2, __hbge2)
#undef CUDA_EMU_OPERATORS

#endif
