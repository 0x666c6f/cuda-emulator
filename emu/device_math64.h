// SPDX-License-Identifier: Apache-2.0
// CUDA's <math.h> functions of FP64 numbers with the bits of a GB10, under their own names: sin(double), std::sin(double), pow, tgamma and the others. Those of FP32 come from
// device_math.h, which this header includes, and like it this one goes after the headers of the C++ library. Outside API 1.
//
// nvcc of CUDA 13.5 makes a sequence of FP64 operations of each, some with a start from the unit for approximate reciprocals. device_math64.cpp has the same sequences, so a
// host's C library has no part in the values. The host has to round to nearest.
#ifndef CUDA_EMULATOR_DEVICE_MATH64_H
#define CUDA_EMULATOR_DEVICE_MATH64_H

namespace emu {
namespace math64 {
double f64_exp(double x);
double f64_exp2(double x);
double f64_exp10(double x);
double f64_expm1(double x);
double f64_log(double x);
double f64_log2(double x);
double f64_log10(double x);
double f64_log1p(double x);
int f64_ilogb(double x);
double f64_logb(double x);
double f64_sin(double x);
double f64_cos(double x);
void f64_sincos(double x, double* s, double* c);
double f64_tan(double x);
double f64_sinpi(double x);
double f64_cospi(double x);
void f64_sincospi(double x, double* s, double* c);
double f64_asin(double x);
double f64_acos(double x);
double f64_atan(double x);
double f64_atan2(double y, double x);
double f64_sinh(double x);
double f64_cosh(double x);
double f64_tanh(double x);
double f64_asinh(double x);
double f64_acosh(double x);
double f64_atanh(double x);
double f64_sqrt(double x);
double f64_rsqrt(double x);
double f64_cbrt(double x);
double f64_rcbrt(double x);
double f64_erf(double x);
double f64_erfc(double x);
double f64_erfcx(double x);
double f64_erfinv(double x);
double f64_erfcinv(double x);
double f64_normcdf(double x);
double f64_normcdfinv(double x);
double f64_lgamma(double x);
double f64_tgamma(double x);
double f64_j0(double x);
double f64_j1(double x);
double f64_y0(double x);
double f64_y1(double x);
double f64_jn(int n, double x);
double f64_yn(int n, double x);
double f64_cyl_bessel_i0(double x);
double f64_cyl_bessel_i1(double x);
double f64_pow(double x, double y);
double f64_powi(double x, int n);
double f64_hypot(double x, double y);
double f64_rhypot(double x, double y);
double f64_norm3d(double x, double y, double z);
double f64_norm4d(double x, double y, double z, double t);
double f64_rnorm3d(double x, double y, double z);
double f64_rnorm4d(double x, double y, double z, double t);
double f64_norm(int n, const double* v);
double f64_rnorm(int n, const double* v);
double f64_fmod(double x, double y);
double f64_remainder(double x, double y);
double f64_remquo(double x, double y, int* quotient);
double f64_fdim(double x, double y);
double f64_fmax(double x, double y);
double f64_fmin(double x, double y);
double f64_fused(double x, double y, double z);
double f64_fabs(double x);
double f64_nextafter(double x, double y);
double f64_floor(double x);
double f64_ceil(double x);
double f64_trunc(double x);
double f64_rint(double x);
double f64_nearbyint(double x);
double f64_round(double x);
long long f64_llrint(double x);
long long f64_llround(double x);
double f64_modf(double x, double* i);
double f64_frexp(double x, int* e);
double f64_ldexp(double x, int n);
double f64_scalbln(double x, long n);
}  // namespace math64
}  // namespace emu

#ifndef CUDA_EMU_MATH64_LIBRARY
#include "device_math.h"

// As in C++ a function with an operand that is not a float is that of double.
#define CUDA_EMU_MATH64_OWN(name)  /* CUDA has these for float and for double only */                           \
  static inline float cuda_emu64_##name(float x) { return cuda_emu_##name##f(x); }                           \
  static inline double cuda_emu64_##name(double x) { return emu::math64::f64_##name(x); }
#define CUDA_EMU_MATH64_ONE(name)                                                                            \
  static inline float cuda_emu64_##name(float x) { return cuda_emu_##name##f(x); }                           \
  template <class T> static inline emu::device_math::Doubles<T> cuda_emu64_##name(T x) { return emu::math64::f64_##name(double(x)); } \
  namespace std { using ::cuda_emu64_##name; }
#define CUDA_EMU_MATH64_TWO(name)                                                                            \
  static inline float cuda_emu64_##name(float x, float y) { return cuda_emu_##name##f(x, y); }               \
  template <class T, class U> static inline emu::device_math::Doubles<T, U> cuda_emu64_##name(T x, U y) { return emu::math64::f64_##name(double(x), double(y)); } \
  namespace std { using ::cuda_emu64_##name; }
CUDA_EMU_MATH64_ONE(sin)
CUDA_EMU_MATH64_ONE(cos)
CUDA_EMU_MATH64_ONE(tan)
CUDA_EMU_MATH64_ONE(exp)
CUDA_EMU_MATH64_ONE(exp2)
CUDA_EMU_MATH64_ONE(expm1)
CUDA_EMU_MATH64_ONE(sinh)
CUDA_EMU_MATH64_ONE(cosh)
CUDA_EMU_MATH64_ONE(tanh)
CUDA_EMU_MATH64_ONE(log)
CUDA_EMU_MATH64_ONE(log10)
CUDA_EMU_MATH64_ONE(log2)
CUDA_EMU_MATH64_ONE(log1p)
CUDA_EMU_MATH64_ONE(logb)
CUDA_EMU_MATH64_ONE(asinh)
CUDA_EMU_MATH64_ONE(acosh)
CUDA_EMU_MATH64_ONE(atanh)
CUDA_EMU_MATH64_ONE(asin)
CUDA_EMU_MATH64_ONE(acos)
CUDA_EMU_MATH64_ONE(atan)
CUDA_EMU_MATH64_ONE(cbrt)
CUDA_EMU_MATH64_ONE(erf)
CUDA_EMU_MATH64_ONE(erfc)
CUDA_EMU_MATH64_ONE(lgamma)
CUDA_EMU_MATH64_ONE(tgamma)
CUDA_EMU_MATH64_ONE(sqrt)
CUDA_EMU_MATH64_ONE(floor)
CUDA_EMU_MATH64_ONE(ceil)
CUDA_EMU_MATH64_ONE(trunc)
CUDA_EMU_MATH64_ONE(rint)
CUDA_EMU_MATH64_ONE(nearbyint)
CUDA_EMU_MATH64_ONE(round)
CUDA_EMU_MATH64_ONE(fabs)
CUDA_EMU_MATH64_OWN(exp10)
CUDA_EMU_MATH64_OWN(sinpi)
CUDA_EMU_MATH64_OWN(cospi)
CUDA_EMU_MATH64_OWN(rsqrt)
CUDA_EMU_MATH64_OWN(rcbrt)
CUDA_EMU_MATH64_OWN(erfcx)
CUDA_EMU_MATH64_OWN(normcdf)
CUDA_EMU_MATH64_OWN(erfinv)
CUDA_EMU_MATH64_OWN(erfcinv)
CUDA_EMU_MATH64_OWN(normcdfinv)
CUDA_EMU_MATH64_TWO(pow)
CUDA_EMU_MATH64_TWO(atan2)
CUDA_EMU_MATH64_TWO(fmod)
CUDA_EMU_MATH64_TWO(remainder)
CUDA_EMU_MATH64_TWO(hypot)
CUDA_EMU_MATH64_TWO(fdim)
CUDA_EMU_MATH64_TWO(nextafter)
CUDA_EMU_MATH64_TWO(fmax)
CUDA_EMU_MATH64_TWO(fmin)
static inline float cuda_emu64_fma(float x, float y, float z) { return cuda_emu_fmaf(x, y, z); }
template <class T, class U, class V> static inline emu::device_math::Doubles<T, U, V> cuda_emu64_fma(T x, U y, V z) { return emu::math64::f64_fused(double(x), double(y), double(z)); }
static inline float cuda_emu64_ldexp(float x, int n) { return cuda_emu_ldexpf(x, n); }
template <class T> static inline emu::device_math::Doubles<T> cuda_emu64_ldexp(T x, int n) { return emu::math64::f64_ldexp(double(x), n); }
static inline float cuda_emu64_scalbn(float x, int n) { return cuda_emu_scalbnf(x, n); }
template <class T> static inline emu::device_math::Doubles<T> cuda_emu64_scalbn(T x, int n) { return emu::math64::f64_ldexp(double(x), n); }
static inline float cuda_emu64_scalbln(float x, long n) { return cuda_emu_scalblnf(x, n); }
template <class T> static inline emu::device_math::Doubles<T> cuda_emu64_scalbln(T x, long n) { return emu::math64::f64_scalbln(double(x), n); }
static inline float cuda_emu64_frexp(float x, int* n) { return cuda_emu_frexpf(x, n); }
static inline double cuda_emu64_frexp(double x, int* n) { return emu::math64::f64_frexp(x, n); }
static inline float cuda_emu64_modf(float x, float* n) { return cuda_emu_modff(x, n); }
static inline double cuda_emu64_modf(double x, double* n) { return emu::math64::f64_modf(x, n); }
static inline float cuda_emu64_remquo(float x, float y, int* n) { return cuda_emu_remquof(x, y, n); }
static inline double cuda_emu64_remquo(double x, double y, int* n) { return emu::math64::f64_remquo(x, y, n); }
static inline void cuda_emu64_sincos(float x, float* s, float* c) { cuda_emu_sincosf(x, s, c); }
static inline void cuda_emu64_sincos(double x, double* s, double* c) { emu::math64::f64_sincos(x, s, c); }
static inline void cuda_emu64_sincospi(float x, float* s, float* c) { cuda_emu_sincospif(x, s, c); }
static inline void cuda_emu64_sincospi(double x, double* s, double* c) { emu::math64::f64_sincospi(x, s, c); }
#define CUDA_EMU_MATH64_X(name, T, from)                                                                     \
  static inline T cuda_emu64_##name(float x) { return cuda_emu_##name##f(x); }                               \
  template <class U, class = emu::device_math::Doubles<U>> static inline T cuda_emu64_##name(U x) { return emu::math64::f64_##from(double(x)); }
CUDA_EMU_MATH64_X(ilogb, int, ilogb)
CUDA_EMU_MATH64_X(lround, long, llround)
CUDA_EMU_MATH64_X(llround, long long, llround)
CUDA_EMU_MATH64_X(lrint, long, llrint)
CUDA_EMU_MATH64_X(llrint, long long, llrint)
#undef CUDA_EMU_MATH64_X
namespace std {
using ::cuda_emu64_fma; using ::cuda_emu64_ldexp; using ::cuda_emu64_scalbn; using ::cuda_emu64_scalbln; using ::cuda_emu64_frexp; using ::cuda_emu64_modf; using ::cuda_emu64_remquo;
using ::cuda_emu64_ilogb; using ::cuda_emu64_lround; using ::cuda_emu64_llround; using ::cuda_emu64_lrint; using ::cuda_emu64_llrint;
}  // namespace std
#undef CUDA_EMU_MATH64_TWO
#undef CUDA_EMU_MATH64_ONE

// Only for double.
static inline double rhypot(double x, double y) { return emu::math64::f64_rhypot(x, y); }
static inline double norm3d(double x, double y, double z) { return emu::math64::f64_norm3d(x, y, z); }
static inline double rnorm3d(double x, double y, double z) { return emu::math64::f64_rnorm3d(x, y, z); }
static inline double norm4d(double x, double y, double z, double w) { return emu::math64::f64_norm4d(x, y, z, w); }
static inline double rnorm4d(double x, double y, double z, double w) { return emu::math64::f64_rnorm4d(x, y, z, w); }
static inline double norm(int dim, double const* p) { return emu::math64::f64_norm(dim, p); }
static inline double rnorm(int dim, double const* p) { return emu::math64::f64_rnorm(dim, p); }
extern "C" {
static inline double cuda_emu64_powi(double x, int n) { return emu::math64::f64_powi(x, n); }  // a program declares powi, as it does powif
}
// The Bessel functions. Macros with an operand, so a variable may still have such a name.
CUDA_EMU_MATH64_OWN(j0)
CUDA_EMU_MATH64_OWN(j1)
CUDA_EMU_MATH64_OWN(y0)
CUDA_EMU_MATH64_OWN(y1)
CUDA_EMU_MATH64_OWN(cyl_bessel_i0)
CUDA_EMU_MATH64_OWN(cyl_bessel_i1)
#undef CUDA_EMU_MATH64_OWN
static inline float cuda_emu64_jn(int n, float x) { return cuda_emu_jnf(n, x); }
static inline double cuda_emu64_jn(int n, double x) { return emu::math64::f64_jn(n, x); }
static inline float cuda_emu64_yn(int n, float x) { return cuda_emu_ynf(n, x); }
static inline double cuda_emu64_yn(int n, double x) { return emu::math64::f64_yn(n, x); }

// The classes of a double: 1 or 0, where a C library may have other numbers, such as -1 for minus infinity.
static inline int cuda_emu64_isinf(double x) { return emu::math64::f64_fabs(x) == __builtin_inf(); }
static inline int cuda_emu64_isnan(double x) { return x != x; }
static inline int cuda_emu64_finite(double x) { return emu::math64::f64_fabs(x) < __builtin_inf(); }
static inline int cuda_emu64_signbit(double x) { return __builtin_signbit(x) != 0; }

// As in device_math.h: for the emulator's headers that a file includes after this one.
namespace emu {
namespace approx_unit {
inline uint32_t cuda_emu64_rsqrt(uint32_t x) { return cuda_emu_rsqrt(x); }
}  // namespace approx_unit
namespace rounding {
template <class F, Mode mode, class T> inline T cuda_emu64_fma(T a, T b, T c) { return cuda_emu_fma<F, mode>(a, b, c); }
template <class F, Mode mode, class T> inline T cuda_emu64_sqrt(T a) { return cuda_emu_sqrt<F, mode>(a); }
}  // namespace rounding
}  // namespace emu

#undef sin
#define sin cuda_emu64_sin
#undef cos
#define cos cuda_emu64_cos
#undef tan
#define tan cuda_emu64_tan
#undef exp
#define exp cuda_emu64_exp
#undef exp2
#define exp2 cuda_emu64_exp2
#undef expm1
#define expm1 cuda_emu64_expm1
#undef sinh
#define sinh cuda_emu64_sinh
#undef cosh
#define cosh cuda_emu64_cosh
#undef tanh
#define tanh cuda_emu64_tanh
#undef log
#define log cuda_emu64_log
#undef log10
#define log10 cuda_emu64_log10
#undef log2
#define log2 cuda_emu64_log2
#undef log1p
#define log1p cuda_emu64_log1p
#undef logb
#define logb cuda_emu64_logb
#undef asinh
#define asinh cuda_emu64_asinh
#undef acosh
#define acosh cuda_emu64_acosh
#undef atanh
#define atanh cuda_emu64_atanh
#undef asin
#define asin cuda_emu64_asin
#undef acos
#define acos cuda_emu64_acos
#undef atan
#define atan cuda_emu64_atan
#undef cbrt
#define cbrt cuda_emu64_cbrt
#undef erf
#define erf cuda_emu64_erf
#undef erfc
#define erfc cuda_emu64_erfc
#undef lgamma
#define lgamma cuda_emu64_lgamma
#undef tgamma
#define tgamma cuda_emu64_tgamma
#undef sqrt
#define sqrt cuda_emu64_sqrt
#undef floor
#define floor cuda_emu64_floor
#undef ceil
#define ceil cuda_emu64_ceil
#undef trunc
#define trunc cuda_emu64_trunc
#undef rint
#define rint cuda_emu64_rint
#undef nearbyint
#define nearbyint cuda_emu64_nearbyint
#undef round
#define round cuda_emu64_round
#undef fabs
#define fabs cuda_emu64_fabs
#undef exp10
#define exp10 cuda_emu64_exp10
#undef sinpi
#define sinpi cuda_emu64_sinpi
#undef cospi
#define cospi cuda_emu64_cospi
#undef rsqrt
#define rsqrt cuda_emu64_rsqrt
#undef rcbrt
#define rcbrt cuda_emu64_rcbrt
#undef erfcx
#define erfcx cuda_emu64_erfcx
#undef normcdf
#define normcdf cuda_emu64_normcdf
#undef erfinv
#define erfinv cuda_emu64_erfinv
#undef erfcinv
#define erfcinv cuda_emu64_erfcinv
#undef normcdfinv
#define normcdfinv cuda_emu64_normcdfinv
#undef pow
#define pow cuda_emu64_pow
#undef atan2
#define atan2 cuda_emu64_atan2
#undef fmod
#define fmod cuda_emu64_fmod
#undef remainder
#define remainder cuda_emu64_remainder
#undef hypot
#define hypot cuda_emu64_hypot
#undef fdim
#define fdim cuda_emu64_fdim
#undef nextafter
#define nextafter cuda_emu64_nextafter
#undef fmax
#define fmax cuda_emu64_fmax
#undef fmin
#define fmin cuda_emu64_fmin
#undef fma
#define fma cuda_emu64_fma
#undef ldexp
#define ldexp cuda_emu64_ldexp
#undef scalbn
#define scalbn cuda_emu64_scalbn
#undef scalbln
#define scalbln cuda_emu64_scalbln
#undef frexp
#define frexp cuda_emu64_frexp
#undef modf
#define modf cuda_emu64_modf
#undef remquo
#define remquo cuda_emu64_remquo
#undef sincos
#define sincos cuda_emu64_sincos
#undef sincospi
#define sincospi cuda_emu64_sincospi
#undef ilogb
#define ilogb cuda_emu64_ilogb
#undef lround
#define lround cuda_emu64_lround
#undef llround
#define llround cuda_emu64_llround
#undef lrint
#define lrint cuda_emu64_lrint
#undef llrint
#define llrint cuda_emu64_llrint
#undef powi
#define powi cuda_emu64_powi
#undef __isinf
#define __isinf(x) cuda_emu64_isinf(x)
#undef __isnan
#define __isnan(x) cuda_emu64_isnan(x)
#undef __finite
#define __finite(x) cuda_emu64_finite(x)
#undef __signbit
#define __signbit(x) cuda_emu64_signbit(x)
#define j0(x) cuda_emu64_j0(x)
#define j1(x) cuda_emu64_j1(x)
#define y0(x) cuda_emu64_y0(x)
#define y1(x) cuda_emu64_y1(x)
#define jn(n, x) cuda_emu64_jn(n, x)
#define yn(n, x) cuda_emu64_yn(n, x)
#define cyl_bessel_i0(x) cuda_emu64_cyl_bessel_i0(x)
#define cyl_bessel_i1(x) cuda_emu64_cyl_bessel_i1(x)

#endif  // CUDA_EMU_MATH64_LIBRARY
#endif
