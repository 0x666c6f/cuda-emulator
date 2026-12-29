// SPDX-License-Identifier: Apache-2.0
// CUDA's FP32 and FP64 arithmetic that rounds up, down or toward zero, its reciprocals and square roots, and its conversions between numbers.
// Outside API 1: a file has them when it includes this header. Subnormals stay. Everything is worked out in integers, so the rounding of the host has no part in it.
//
//   __fadd, __fsub, __fmul, __fdiv, __fsqrt, __fmaf, __dadd, __dsub, __dmul, __ddiv   _rz _ru _rd (their _rn are elsewhere)
//   __frcp, __fmaf_ieee, __dsqrt, __drcp, __fma                                       _rn _rz _ru _rd, and __frsqrt_rn
//   __float2, __double2 to int, uint, ll, ull                                         _rn _rz _ru _rd (__float2int_rn is in cuda_emu.h)
//   __double2float, and __int2float, __uint2float, __ll2, __ull2 to float, double      _rn _rz _ru _rd, and __int2double_rn, __uint2double_rn
#ifndef CUDA_EMULATOR_ROUNDING_H
#define CUDA_EMULATOR_ROUNDING_H

#include "cuda_emu.h"
#include "round_mode.h"
#include <type_traits>

namespace emu {
namespace rounding {

typedef unsigned __int128 Wide;
enum Mode { rn, rz, ru, rd };
struct F32 {
  typedef float Value;
  typedef uint32_t Bits;
  static constexpr int M = 23, E = 8;
  static constexpr Bits kNan = 0x7FFFFFFFu;
};
struct F64 {
  typedef double Value;
  typedef uint64_t Bits;
  static constexpr int M = 52, E = 11;
  static constexpr Bits kNan = 0xFFF8000000000000u;
};

// A number is m * 2^e. The last bit of m may stand for all that is lost below it, if m has more than two bits below the last place of the answer.
struct Number {
  enum Kind { finite, infinite, nan } kind;
  bool negative;
  Wide m;
  int e;
};
inline int width(Wide m) { return uint64_t(m >> 64) ? 128 - __builtin_clzll(uint64_t(m >> 64)) : uint64_t(m) ? 64 - __builtin_clzll(uint64_t(m)) : 0; }
inline Wide shifted_down(Wide m, int by) { return by <= 0 ? m : by > 127 ? Wide(m != 0) : m >> by | Wide((m & ((Wide(1) << by) - 1)) != 0); }

template <class F> inline Number number(typename F::Value v) {
  const typename F::Bits w = bits<typename F::Bits>(v), low = w & ((typename F::Bits(1) << F::M) - 1);
  const int field = int(w >> F::M) & ((1 << F::E) - 1), top = (1 << F::E) - 1;
  if (field == top) return {low ? Number::nan : Number::infinite, bool(w >> (F::M + F::E)), 0, 0};
  return {Number::finite, bool(w >> (F::M + F::E)), Wide(low) | (field ? Wide(1) << F::M : 0), (field ? field : 1) - (top >> 1) - F::M};
}
template <class F> inline typename F::Value special(bool negative, bool infinite) {
  typedef typename F::Bits B;
  return bits<typename F::Value>(B(B(negative) << (F::M + F::E) | (infinite ? B((1 << F::E) - 1) << F::M : 0)));
}
template <class F> inline typename F::Value nan() { return bits<typename F::Value>(F::kNan); }
// The answer when an operand is a NaN: FP32 has one NaN, and so has FP16 in half.h. FP64 gives the first operand here that is one, made quiet, with its sign and its other bits.
template <class F> inline typename F::Value passed(typename F::Value a, typename F::Value b, typename F::Value c) {
  if (sizeof(typename F::Bits) != 8) return nan<F>();
  const typename F::Value v = number<F>(a).kind == Number::nan ? a : number<F>(b).kind == Number::nan ? b : c;
  return bits<typename F::Value>(typename F::Bits(bits<typename F::Bits>(v) | typename F::Bits(1) << (F::M - 1)));
}

// Whether the part that is cut off adds one to the last place.
inline bool up(bool negative, bool odd, Wide rest, Wide half, Mode mode) {
  if (mode == rn) return rest > half || (rest == half && odd);
  return rest != 0 && ((mode == ru && !negative) || (mode == rd && negative));
}
template <class F, Mode mode> inline typename F::Value rounded(bool negative, Wide m, int e) {
  typedef typename F::Bits B;
  if (m == 0) return special<F>(negative, false);
  const int least = 2 - (1 << (F::E - 1)) - F::M, wanted = e + width(m) - (F::M + 1), last = wanted < least ? least : wanted, by = last - e;
  B kept;
  if (by <= 0) kept = B(m << -by);
  else {
    if (by > 126) m = 1;  // far below half of the last place
    const int cut = by > 126 ? 3 : by;
    kept = B(m >> cut);
    kept += up(negative, kept & 1, m & ((Wide(1) << cut) - 1), Wide(1) << (cut - 1), mode);
  }
  const B infinity = B((1 << F::E) - 1) << F::M;
  if (last - least >= (1 << F::E) - 2) kept = infinity;
  else kept += B(last - least) << F::M;  // the first bit of a normal number carries into the exponent
  if (kept >= infinity) kept = mode == rn || mode == (negative ? rd : ru) ? infinity : infinity - 1;
  return bits<typename F::Value>(B(B(negative) << (F::M + F::E) | kept));
}

template <class F, Mode mode> inline typename F::Value sum(Number a, Number b) {
  if (a.kind == Number::nan || b.kind == Number::nan) return nan<F>();
  if (a.kind == Number::infinite || b.kind == Number::infinite) {
    if (a.kind == b.kind && a.negative != b.negative) return nan<F>();
    return special<F>(a.kind == Number::infinite ? a.negative : b.negative, true);
  }
  if (!a.m && !b.m) return special<F>(a.negative == b.negative ? a.negative : mode == rd, false);
  if (!a.m || !b.m) return a.m ? rounded<F, mode>(a.negative, a.m, a.e) : rounded<F, mode>(b.negative, b.m, b.e);
  if (a.e + width(a.m) < b.e + width(b.m)) {
    const Number c = a;
    a = b, b = c;
  }
  const int by = 126 - width(a.m), low = a.e - by;  // a starts at bit 125, so a sum still fits
  const Wide x = a.m << by, y = b.e >= low ? b.m << (b.e - low) : shifted_down(b.m, low - b.e);
  if (a.negative == b.negative) return rounded<F, mode>(a.negative, x + y, low);
  if (x == y) return special<F>(mode == rd, false);
  return x > y ? rounded<F, mode>(a.negative, x - y, low) : rounded<F, mode>(b.negative, y - x, low);
}
inline Number product(const Number& a, const Number& b) {
  const bool negative = a.negative != b.negative;
  if (a.kind == Number::nan || b.kind == Number::nan) return {Number::nan, false, 0, 0};
  if (a.kind == Number::infinite || b.kind == Number::infinite)
    return {(a.kind == Number::finite && !a.m) || (b.kind == Number::finite && !b.m) ? Number::nan : Number::infinite, negative, 0, 0};
  return {Number::finite, negative, a.m * b.m, a.e + b.e};
}
template <class F, Mode mode> inline typename F::Value mul(typename F::Value x, typename F::Value y) {
  const Number a = number<F>(x), b = number<F>(y), p = product(a, b);
  if (a.kind == Number::nan || b.kind == Number::nan) return passed<F>(y, x, x);
  return p.kind == Number::nan ? nan<F>() : p.kind == Number::infinite ? special<F>(p.negative, true) : rounded<F, mode>(p.negative, p.m, p.e);
}
template <class F, Mode mode> inline typename F::Value add(typename F::Value x, typename F::Value y) {
  const Number a = number<F>(x), b = number<F>(y);
  return a.kind == Number::nan || b.kind == Number::nan ? passed<F>(y, x, x) : sum<F, mode>(a, b);
}
template <class F, Mode mode> inline typename F::Value sub(typename F::Value x, typename F::Value y) {
  const Number a = number<F>(x);
  Number b = number<F>(y);
  if (a.kind == Number::nan || b.kind == Number::nan) return passed<F>(y, x, x);
  b.negative = !b.negative;
  return sum<F, mode>(a, b);
}
template <class F, Mode mode> inline typename F::Value fma(typename F::Value x, typename F::Value y, typename F::Value z) {
  const Number a = number<F>(x), b = number<F>(y), c = number<F>(z);
  if (a.kind == Number::nan || b.kind == Number::nan || c.kind == Number::nan) return passed<F>(y, z, x);
  return sum<F, mode>(product(a, b), c);
}
template <class F, Mode mode> inline typename F::Value div(typename F::Value x, typename F::Value y) {
  const Number a = number<F>(x), b = number<F>(y);
  const bool negative = a.negative != b.negative;
  if (a.kind == Number::nan || b.kind == Number::nan) return passed<F>(x, y, y);
  if (a.kind == b.kind && (a.kind == Number::infinite || (!a.m && !b.m))) return nan<F>();
  if (a.kind == Number::infinite || (b.kind == Number::finite && !b.m)) return special<F>(negative, true);
  if (b.kind == Number::infinite || !a.m) return special<F>(negative, false);
  const int by = 127 - width(a.m);
  const Wide n = a.m << by, q = n / b.m;  // at least 74 bits
  return rounded<F, mode>(negative, q | Wide(q * b.m != n), a.e - by - b.e);
}
inline uint64_t root(Wide v) {  // the largest r with r * r <= v, for v below 2^126
  uint64_t r = 0;
  for (int i = 62; i >= 0; --i) {
    const uint64_t t = r | uint64_t(1) << i;
    if (Wide(t) * t <= v) r = t;
  }
  return r;
}
template <class F, Mode mode> inline typename F::Value sqrt(typename F::Value x) {
  const Number a = number<F>(x);
  if (a.kind == Number::nan) return passed<F>(x, x, x);
  if (a.negative && (a.m || a.kind == Number::infinite)) return nan<F>();
  if (a.kind == Number::infinite || !a.m) return x;
  int by = 125 - width(a.m);
  by -= (a.e - by) & 1;
  const Wide v = a.m << by;
  const uint64_t r = root(v);
  return rounded<F, mode>(false, Wide(r) << 1 | Wide(Wide(r) * r != v), (a.e - by) / 2 - 1);
}
// 1 / sqrt(x), rounded once
inline float reciprocal_root(float x) {
  const Number a = number<F32>(x);
  if (a.kind == Number::nan) return nan<F32>();
  if (a.kind == Number::finite && !a.m) return special<F32>(a.negative, true);
  if (a.negative) return nan<F32>();
  if (a.kind == Number::infinite) return 0.0f;
  const int by = 24 - width(a.m) + ((a.e - (24 - width(a.m))) & 1);
  const Wide m = a.m << by, one = Wide(1) << 124;
  const uint64_t r = root(one / m);
  return rounded<F32, rn>(false, Wide(r) << 1 | Wide(Wide(r) * r * m != one), -(a.e - by) / 2 - 62 - 1);
}

// A number past the integer's ends gives that end. A NaN gives 2^63 where the integer has 64 bits; where it has 32, 2^31 from FP64 and 0 from FP32.
template <class F, class I, Mode mode> inline I integer(typename F::Value v) {
  constexpr bool has_sign = I(-1) < I(0);
  constexpr int size = 8 * sizeof(I);
  const Number a = number<F>(v);
  if (a.kind == Number::nan) return size == 64 ? I(uint64_t(1) << 63) : I(F::M == 52 ? 1u << 31 : 0u);
  const Wide most = has_sign ? (Wide(1) << (size - 1)) - 1 + a.negative : a.negative ? 0 : (Wide(1) << (size - 1) << 1) - 1;
  Wide m = most;
  if (a.kind == Number::finite && a.e + width(a.m) <= 65) {
    if (a.e >= 0) m = a.m << a.e;
    else {
      const int by = -a.e > 126 ? 3 : -a.e;
      const Wide low = -a.e > 126 ? Wide(a.m != 0) : a.m;
      m = low >> by;
      m += up(a.negative, bool(m & 1), low & ((Wide(1) << by) - 1), Wide(1) << (by - 1), mode);
    }
    m = m > most ? most : m;
  }
  return a.negative ? I(0u - uint64_t(m)) : I(uint64_t(m));
}
template <class F, class I, Mode mode> inline typename F::Value from(I v) {
  const bool negative = v < I(0);
  return rounded<F, mode>(negative, negative ? 0u - uint64_t(v) : uint64_t(v), 0);
}
template <Mode mode> inline float narrow(double v) {
  const Number a = number<F64>(v);
  if (a.kind == Number::nan) {  // the sign and the first bits of a NaN stay, and it becomes quiet
    const uint64_t w = bits<uint64_t>(v);
    return bits<float>(uint32_t(w >> 63) << 31 | 0x7FC00000u | (uint32_t(w >> 29) & 0x3FFFFFu));
  }
  return a.kind == Number::infinite ? special<F32>(a.negative, true) : rounded<F32, mode>(a.negative, a.m, a.e);
}

}  // namespace rounding
}  // namespace emu

#define CUDA_EMU_FN1(name, R, A, e) static inline R name(A x) { using namespace emu::rounding; return e; }
#define CUDA_EMU_FN2(name, R, e) static inline R name(R x, R y) { using namespace emu::rounding; return e; }
#define CUDA_EMU_FN3(name, R, e) static inline R name(R x, R y, R z) { using namespace emu::rounding; return e; }
#define CUDA_EMU_DIRECTED(m)                                   \
  CUDA_EMU_FN2(__fadd_##m, float, (add<F32, m>(x, y)))         \
  CUDA_EMU_FN2(__fsub_##m, float, (sub<F32, m>(x, y)))         \
  CUDA_EMU_FN2(__fmul_##m, float, (mul<F32, m>(x, y)))         \
  CUDA_EMU_FN2(__fdiv_##m, float, (div<F32, m>(x, y)))         \
  CUDA_EMU_FN3(__fmaf_##m, float, (fma<F32, m>(x, y, z)))      \
  CUDA_EMU_FN1(__fsqrt_##m, float, float, (sqrt<F32, m>(x)))   \
  CUDA_EMU_FN2(__dadd_##m, double, (add<F64, m>(x, y)))        \
  CUDA_EMU_FN2(__dsub_##m, double, (sub<F64, m>(x, y)))        \
  CUDA_EMU_FN2(__dmul_##m, double, (mul<F64, m>(x, y)))        \
  CUDA_EMU_FN2(__ddiv_##m, double, (div<F64, m>(x, y)))        \
  CUDA_EMU_FN1(__float2int_##m, int, float, (integer<F32, int, m>(x)))
#define CUDA_EMU_ALL(m)                                                                                    \
  CUDA_EMU_FN1(__frcp_##m, float, float, (div<F32, m>(1.0f, x)))                                           \
  CUDA_EMU_FN3(__fmaf_ieee_##m, float, (fma<F32, m>(x, y, z)))                                             \
  CUDA_EMU_FN1(__dsqrt_##m, double, double, (sqrt<F64, m>(x)))                                             \
  CUDA_EMU_FN1(__drcp_##m, double, double, (div<F64, m>(1.0, x)))                                          \
  CUDA_EMU_FN3(__fma_##m, double, (fma<F64, m>(x, y, z)))                                                  \
  CUDA_EMU_FN1(__float2uint_##m, unsigned int, float, (integer<F32, unsigned int, m>(x)))                  \
  CUDA_EMU_FN1(__float2ll_##m, long long, float, (integer<F32, long long, m>(x)))                          \
  CUDA_EMU_FN1(__float2ull_##m, unsigned long long, float, (integer<F32, unsigned long long, m>(x)))       \
  CUDA_EMU_FN1(__double2int_##m, int, double, (integer<F64, int, m>(x)))                                   \
  CUDA_EMU_FN1(__double2uint_##m, unsigned int, double, (integer<F64, unsigned int, m>(x)))                \
  CUDA_EMU_FN1(__double2ll_##m, long long, double, (integer<F64, long long, m>(x)))                        \
  CUDA_EMU_FN1(__double2ull_##m, unsigned long long, double, (integer<F64, unsigned long long, m>(x)))     \
  CUDA_EMU_FN1(__double2float_##m, float, double, (narrow<m>(x)))                                          \
  CUDA_EMU_FN1(__int2float_##m, float, int, (from<F32, int, m>(x)))                                        \
  CUDA_EMU_FN1(__uint2float_##m, float, unsigned int, (from<F32, unsigned int, m>(x)))                     \
  CUDA_EMU_FN1(__ll2float_##m, float, long long, (from<F32, long long, m>(x)))                             \
  CUDA_EMU_FN1(__ull2float_##m, float, unsigned long long, (from<F32, unsigned long long, m>(x)))          \
  CUDA_EMU_FN1(__ll2double_##m, double, long long, (from<F64, long long, m>(x)))                           \
  CUDA_EMU_FN1(__ull2double_##m, double, unsigned long long, (from<F64, unsigned long long, m>(x)))
CUDA_EMU_DIRECTED(rz)
CUDA_EMU_DIRECTED(ru)
CUDA_EMU_DIRECTED(rd)
CUDA_EMU_ALL(rn)
CUDA_EMU_ALL(rz)
CUDA_EMU_ALL(ru)
CUDA_EMU_ALL(rd)
CUDA_EMU_FN1(__int2double_rn, double, int, (from<F64, int, rn>(x)))
CUDA_EMU_FN1(__uint2double_rn, double, unsigned int, (from<F64, unsigned int, rn>(x)))
CUDA_EMU_FN1(__frsqrt_rn, float, float, reciprocal_root(x))
#undef CUDA_EMU_ALL
#undef CUDA_EMU_DIRECTED
#undef CUDA_EMU_FN3
#undef CUDA_EMU_FN2
#undef CUDA_EMU_FN1


// CUDA's arithmetic and conversions to binary64 default to nearest.
// Conversions to integer default to truncation. The fourth argument of
// fma is required, so calls to the standard three-argument fma are unchanged.
namespace emu {
namespace rounding {
template <class Op>
inline auto select_mode(cudaRoundMode mode, Op op) {
  switch (mode) {
    case cudaRoundNearest: return op(std::integral_constant<Mode, rn>{});
    case cudaRoundZero: return op(std::integral_constant<Mode, rz>{});
    case cudaRoundPosInf: return op(std::integral_constant<Mode, ru>{});
    case cudaRoundMinInf: return op(std::integral_constant<Mode, rd>{});
  }
  stop("unsupported cudaRoundMode");
}
}  // namespace rounding
}  // namespace emu

static inline double dadd(double x, double y, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return emu::rounding::add<F64, m>(x, y); });
}
static inline double dmul(double x, double y, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return emu::rounding::mul<F64, m>(x, y); });
}
static inline double dsub(double x, double y, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return emu::rounding::sub<F64, m>(x, y); });
}
static inline double fma(double x, double y, double z, cudaRoundMode mode) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return emu::rounding::fma<F64, m>(x, y, z); });
}
static inline int double2int(double x, cudaRoundMode mode = cudaRoundZero) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return integer<F64, int, m>(x); });
}
static inline double int2double(int x, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return from<F64, int, m>(x); });
}
static inline unsigned int double2uint(double x, cudaRoundMode mode = cudaRoundZero) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return integer<F64, unsigned int, m>(x); });
}
static inline double uint2double(unsigned int x, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return from<F64, unsigned int, m>(x); });
}
static inline long long double2ll(double x, cudaRoundMode mode = cudaRoundZero) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return integer<F64, long long, m>(x); });
}
static inline double ll2double(long long x, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return from<F64, long long, m>(x); });
}
static inline unsigned long long double2ull(double x, cudaRoundMode mode = cudaRoundZero) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return integer<F64, unsigned long long, m>(x); });
}
static inline double ull2double(unsigned long long x, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  return select_mode(mode, [=](auto m) { return from<F64, unsigned long long, m>(x); });
}

static inline double float2double(float x, cudaRoundMode mode = cudaRoundNearest) {
  using namespace emu::rounding;
  if (unsigned(mode) > cudaRoundMinInf) emu::stop("unsupported cudaRoundMode");
  const Number a = number<F32>(x);
  if (a.kind == Number::nan) {
    const uint64_t bits = emu::bits<uint32_t>(x);
    return emu::bits<double>(((bits >> 31) << 63) | 0x7ff8000000000000ull | ((bits & 0x7fffff) << 29));
  }
  if (a.kind == Number::infinite) return special<F64>(a.negative, true);
  return rounded<F64, rn>(a.negative, a.m, a.e);  // exact widening
}

#endif
