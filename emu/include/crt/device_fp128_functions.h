// SPDX-License-Identifier: Apache-2.0
// CUDA's functions of 128-bit floating-point numbers, __nv_fp128_sin and the others, with the bits of a GB10. As in CUDA they are there for the compilers that have the type:
// _Float128 of GCC 13 and newer, on x86-64 and Arm, and __float128 on x86-64. docs/CUDA_SCOPE.md has the list.
#ifndef __NV_DISABLE_DEVICE_FP128_FUNCTIONS__
#ifndef __DEVICE_FP128_FUNCTIONS_H__
#define __DEVICE_FP128_FUNCTIONS_H__

#include <string.h>

#include "../../cuda_builtins.h"
#include "../../device_fp128.h"

#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
#define __FLOAT128_CPP_SPELLING_ENABLED__
#endif
#if defined(__GNUC__) && !defined(__clang__) && (defined(__x86_64__) || defined(__aarch64__)) && (__GNUC__ > 13 || (__GNUC__ == 13 && __GNUC_MINOR__ >= 1))
#define __FLOAT128_C_SPELLING_ENABLED__
#endif

namespace emu {
namespace fp128 {
template <class T> inline Words words(T x) { Words w; memcpy(&w, &x, 16); return w; }
template <class T> inline T number(Words w) { T x; memcpy(&x, &w, 16); return x; }
}  // namespace fp128
}  // namespace emu

#define CUDA_EMU_FP128(T) \
  __device__ static inline T __nv_fp128_acos(T x) { return emu::fp128::number<T>(emu::fp128::fp128_acos(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_acosh(T x) { return emu::fp128::number<T>(emu::fp128::fp128_acosh(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_add(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_add(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_asin(T x) { return emu::fp128::number<T>(emu::fp128::fp128_asin(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_asinh(T x) { return emu::fp128::number<T>(emu::fp128::fp128_asinh(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_atan(T x) { return emu::fp128::number<T>(emu::fp128::fp128_atan(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_atanh(T x) { return emu::fp128::number<T>(emu::fp128::fp128_atanh(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_ceil(T x) { return emu::fp128::number<T>(emu::fp128::fp128_ceil(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_copysign(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_copysign(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_cos(T x) { return emu::fp128::number<T>(emu::fp128::fp128_cos(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_cosh(T x) { return emu::fp128::number<T>(emu::fp128::fp128_cosh(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_div(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_div(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_exp10(T x) { return emu::fp128::number<T>(emu::fp128::fp128_exp10(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_exp2(T x) { return emu::fp128::number<T>(emu::fp128::fp128_exp2(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_exp(T x) { return emu::fp128::number<T>(emu::fp128::fp128_exp(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_expm1(T x) { return emu::fp128::number<T>(emu::fp128::fp128_expm1(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_fabs(T x) { return emu::fp128::number<T>(emu::fp128::fp128_fabs(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_fdim(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_fdim(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_floor(T x) { return emu::fp128::number<T>(emu::fp128::fp128_floor(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_fma(T x, T y, T z) { return emu::fp128::number<T>(emu::fp128::fp128_fma(emu::fp128::words(x), emu::fp128::words(y), emu::fp128::words(z))); } \
  __device__ static inline T __nv_fp128_fmax(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_fmax(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_fmin(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_fmin(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_fmod(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_fmod(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_frexp(T x, int* nptr) { return emu::fp128::number<T>(emu::fp128::fp128_frexp(emu::fp128::words(x), nptr)); } \
  __device__ static inline T __nv_fp128_hypot(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_hypot(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline int __nv_fp128_ilogb(T x) { return emu::fp128::fp128_ilogb(emu::fp128::words(x)); } \
  __device__ static inline int __nv_fp128_isnan(T x) { return emu::fp128::fp128_isnan(emu::fp128::words(x)); } \
  __device__ static inline int __nv_fp128_isunordered(T x, T y) { return emu::fp128::fp128_isunordered(emu::fp128::words(x), emu::fp128::words(y)); } \
  __device__ static inline T __nv_fp128_ldexp(T x, int exp) { return emu::fp128::number<T>(emu::fp128::fp128_ldexp(emu::fp128::words(x), exp)); } \
  __device__ static inline T __nv_fp128_log10(T x) { return emu::fp128::number<T>(emu::fp128::fp128_log10(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_log1p(T x) { return emu::fp128::number<T>(emu::fp128::fp128_log1p(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_log2(T x) { return emu::fp128::number<T>(emu::fp128::fp128_log2(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_log(T x) { return emu::fp128::number<T>(emu::fp128::fp128_log(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_modf(T x, T* iptr) { emu::fp128::Words whole; const T rest = emu::fp128::number<T>(emu::fp128::fp128_modf(emu::fp128::words(x), &whole)); *iptr = emu::fp128::number<T>(whole); return rest; } \
  __device__ static inline T __nv_fp128_mul(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_mul(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_pow(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_pow(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_remainder(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_remainder(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_rint(T x) { return emu::fp128::number<T>(emu::fp128::fp128_rint(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_round(T x) { return emu::fp128::number<T>(emu::fp128::fp128_round(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_sin(T x) { return emu::fp128::number<T>(emu::fp128::fp128_sin(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_sinh(T x) { return emu::fp128::number<T>(emu::fp128::fp128_sinh(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_sqrt(T x) { return emu::fp128::number<T>(emu::fp128::fp128_sqrt(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_sub(T x, T y) { return emu::fp128::number<T>(emu::fp128::fp128_sub(emu::fp128::words(x), emu::fp128::words(y))); } \
  __device__ static inline T __nv_fp128_tan(T x) { return emu::fp128::number<T>(emu::fp128::fp128_tan(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_tanh(T x) { return emu::fp128::number<T>(emu::fp128::fp128_tanh(emu::fp128::words(x))); } \
  __device__ static inline T __nv_fp128_trunc(T x) { return emu::fp128::number<T>(emu::fp128::fp128_trunc(emu::fp128::words(x))); }
#ifdef __FLOAT128_CPP_SPELLING_ENABLED__
CUDA_EMU_FP128(__float128)
#endif
#ifdef __FLOAT128_C_SPELLING_ENABLED__
CUDA_EMU_FP128(_Float128)
#endif
#undef CUDA_EMU_FP128

#endif
#endif  // __NV_DISABLE_DEVICE_FP128_FUNCTIONS__
