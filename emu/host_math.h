// SPDX-License-Identifier: Apache-2.0
// The functions of <math.h> as nvcc has them in one source: a kernel gets those of the device, and host code those of the host's C library. For tools/emu_nvcc.py, behind device_math64.h.
// A __host__ __device__ function gets the one or the other by where it runs. Functions that are exact on both sides, such as sqrt and floor, stay with those of the device. Outside API 1.
#ifndef CUDA_EMULATOR_HOST_MATH_H
#define CUDA_EMULATOR_HOST_MATH_H

#include "cuda_emu.h"
#include "device_math64.h"

namespace emu {
namespace host_math {
inline bool device() { return B.cur && B.cur->state == RUN; }
}  // namespace host_math
}  // namespace emu

#define CUDA_EMU_HOST_ONE(name)                                                                              \
  static inline float cuda_emu_at_##name##f(float x) { return emu::host_math::device() ? cuda_emu_##name##f(x) : __builtin_##name##f(x); } \
  static inline float cuda_emu_at_##name(float x) { return cuda_emu_at_##name##f(x); }                       \
  template <class T> static inline emu::device_math::Doubles<T> cuda_emu_at_##name(T x) { return emu::host_math::device() ? emu::math64::f64_##name(double(x)) : __builtin_##name(double(x)); } \
  namespace std { using ::cuda_emu_at_##name; using ::cuda_emu_at_##name##f; }
#define CUDA_EMU_HOST_TWO(name)                                                                              \
  static inline float cuda_emu_at_##name##f(float x, float y) { return emu::host_math::device() ? cuda_emu_##name##f(x, y) : __builtin_##name##f(x, y); } \
  static inline float cuda_emu_at_##name(float x, float y) { return cuda_emu_at_##name##f(x, y); }           \
  template <class T, class U> static inline emu::device_math::Doubles<T, U> cuda_emu_at_##name(T x, U y) {   \
    return emu::host_math::device() ? emu::math64::f64_##name(double(x), double(y)) : __builtin_##name(double(x), double(y)); \
  }                                                                                                          \
  namespace std { using ::cuda_emu_at_##name; using ::cuda_emu_at_##name##f; }
CUDA_EMU_HOST_ONE(sin)
CUDA_EMU_HOST_ONE(cos)
CUDA_EMU_HOST_ONE(tan)
CUDA_EMU_HOST_ONE(exp)
CUDA_EMU_HOST_ONE(exp2)
CUDA_EMU_HOST_ONE(expm1)
CUDA_EMU_HOST_ONE(sinh)
CUDA_EMU_HOST_ONE(cosh)
CUDA_EMU_HOST_ONE(tanh)
CUDA_EMU_HOST_ONE(log)
CUDA_EMU_HOST_ONE(log10)
CUDA_EMU_HOST_ONE(log2)
CUDA_EMU_HOST_ONE(log1p)
CUDA_EMU_HOST_ONE(asinh)
CUDA_EMU_HOST_ONE(acosh)
CUDA_EMU_HOST_ONE(atanh)
CUDA_EMU_HOST_ONE(asin)
CUDA_EMU_HOST_ONE(acos)
CUDA_EMU_HOST_ONE(atan)
CUDA_EMU_HOST_ONE(cbrt)
CUDA_EMU_HOST_ONE(erf)
CUDA_EMU_HOST_ONE(erfc)
CUDA_EMU_HOST_ONE(lgamma)
CUDA_EMU_HOST_ONE(tgamma)
CUDA_EMU_HOST_TWO(pow)
CUDA_EMU_HOST_TWO(atan2)
CUDA_EMU_HOST_TWO(hypot)
CUDA_EMU_HOST_TWO(fmax)
CUDA_EMU_HOST_TWO(fmin)
#undef CUDA_EMU_HOST_ONE
#undef CUDA_EMU_HOST_TWO
static inline void cuda_emu_at_sincosf(float x, float* s, float* c) { emu::host_math::device() ? cuda_emu_sincosf(x, s, c) : __builtin_sincosf(x, s, c); }
static inline void cuda_emu_at_sincos(float x, float* s, float* c) { cuda_emu_at_sincosf(x, s, c); }
static inline void cuda_emu_at_sincos(double x, double* s, double* c) { emu::host_math::device() ? emu::math64::f64_sincos(x, s, c) : __builtin_sincos(x, s, c); }
#undef sincosf
#define sincosf cuda_emu_at_sincosf
#undef sincos
#define sincos cuda_emu_at_sincos
#undef sin
#define sin cuda_emu_at_sin
#undef sinf
#define sinf cuda_emu_at_sinf
#undef cos
#define cos cuda_emu_at_cos
#undef cosf
#define cosf cuda_emu_at_cosf
#undef tan
#define tan cuda_emu_at_tan
#undef tanf
#define tanf cuda_emu_at_tanf
#undef exp
#define exp cuda_emu_at_exp
#undef expf
#define expf cuda_emu_at_expf
#undef exp2
#define exp2 cuda_emu_at_exp2
#undef exp2f
#define exp2f cuda_emu_at_exp2f
#undef expm1
#define expm1 cuda_emu_at_expm1
#undef expm1f
#define expm1f cuda_emu_at_expm1f
#undef sinh
#define sinh cuda_emu_at_sinh
#undef sinhf
#define sinhf cuda_emu_at_sinhf
#undef cosh
#define cosh cuda_emu_at_cosh
#undef coshf
#define coshf cuda_emu_at_coshf
#undef tanh
#define tanh cuda_emu_at_tanh
#undef tanhf
#define tanhf cuda_emu_at_tanhf
#undef log
#define log cuda_emu_at_log
#undef logf
#define logf cuda_emu_at_logf
#undef log10
#define log10 cuda_emu_at_log10
#undef log10f
#define log10f cuda_emu_at_log10f
#undef log2
#define log2 cuda_emu_at_log2
#undef log2f
#define log2f cuda_emu_at_log2f
#undef log1p
#define log1p cuda_emu_at_log1p
#undef log1pf
#define log1pf cuda_emu_at_log1pf
#undef asinh
#define asinh cuda_emu_at_asinh
#undef asinhf
#define asinhf cuda_emu_at_asinhf
#undef acosh
#define acosh cuda_emu_at_acosh
#undef acoshf
#define acoshf cuda_emu_at_acoshf
#undef atanh
#define atanh cuda_emu_at_atanh
#undef atanhf
#define atanhf cuda_emu_at_atanhf
#undef asin
#define asin cuda_emu_at_asin
#undef asinf
#define asinf cuda_emu_at_asinf
#undef acos
#define acos cuda_emu_at_acos
#undef acosf
#define acosf cuda_emu_at_acosf
#undef atan
#define atan cuda_emu_at_atan
#undef atanf
#define atanf cuda_emu_at_atanf
#undef cbrt
#define cbrt cuda_emu_at_cbrt
#undef cbrtf
#define cbrtf cuda_emu_at_cbrtf
#undef erf
#define erf cuda_emu_at_erf
#undef erff
#define erff cuda_emu_at_erff
#undef erfc
#define erfc cuda_emu_at_erfc
#undef erfcf
#define erfcf cuda_emu_at_erfcf
#undef lgamma
#define lgamma cuda_emu_at_lgamma
#undef lgammaf
#define lgammaf cuda_emu_at_lgammaf
#undef tgamma
#define tgamma cuda_emu_at_tgamma
#undef tgammaf
#define tgammaf cuda_emu_at_tgammaf
#undef pow
#define pow cuda_emu_at_pow
#undef powf
#define powf cuda_emu_at_powf
#undef atan2
#define atan2 cuda_emu_at_atan2
#undef atan2f
#define atan2f cuda_emu_at_atan2f
#undef hypot
#define hypot cuda_emu_at_hypot
#undef hypotf
#define hypotf cuda_emu_at_hypotf
#undef fmax
#define fmax cuda_emu_at_fmax
#undef fmaxf
#define fmaxf cuda_emu_at_fmaxf
#undef fmin
#define fmin cuda_emu_at_fmin
#undef fminf
#define fminf cuda_emu_at_fminf
#endif
