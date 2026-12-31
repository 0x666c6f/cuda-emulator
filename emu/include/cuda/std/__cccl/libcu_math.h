// SPDX-License-Identifier: Apache-2.0
// The mathematical functions of libcu++ with the bits of a GB10. <cuda/std/cmath> calls __builtin_expf and its like, which nvcc makes into CUDA's functions and g++ into those of the C library.
// include/cuda/std/__cccl/prologue.h gives the bodies of libcu++'s functions these in their place: in a kernel the functions of device_math.h, and on the host and in a constant expression the
// builtin, as with nvcc. An FP64 function that device_math.h leaves to the C library is that one here too. Part of cccl.h, so it is not with the headers of emu/ that compile alone (tests/kernel_names), but beside prologue.h.
#ifndef CUDA_EMULATOR_LIBCU_MATH_H
#define CUDA_EMULATOR_LIBCU_MATH_H

#ifndef CUDA_EMU_CCCL
#error "libcu_math.h is a part of cccl.h"
#endif
#include <math.h>
#include <stdlib.h>

#ifndef CUDA_EMULATOR_DEVICE_MATH_H
#define CUDA_EMU_DEVICE_MATH_WITHOUT_NAMES
#include "device_math.h"
#undef CUDA_EMU_DEVICE_MATH_WITHOUT_NAMES
#endif

// nvcc.h stands for CUDA 13.5, and device_math.h for 13.0 where a function has another sequence there.
struct cuda_emu_libcu_13_5 {
  static float expm1(float x) { return emu::device_math::Functions::expm1<13050>(x); }
  static float erf(float x) { return emu::device_math::Functions::erf<13050>(x); }
  static double expm1(double x) { return cuda_emu_expm1(x); }
  static double erf(double x) { return cuda_emu_erf(x); }
};

// X(name, result for a T, parameters, arguments). T is float, whose builtin has an f at its end, or double.
#define CUDA_EMU_LIBCU(name, R, params, args) CUDA_EMU_LIBCU_AS(name, cuda_emu_##name, R, params, args)
#define CUDA_EMU_LIBCU_AS(name, device, R, params, args)                                                                      \
  template <class T> constexpr R cuda_emu_libcu_##name params {                                                    \
    if (__builtin_is_constant_evaluated() || !emu::cccl::in_kernel()) {                                            \
      if constexpr (sizeof(T) == 4) return __builtin_##name##f args;                                               \
      else return __builtin_##name args;                                                                           \
    }                                                                                                              \
    return device args;                                                                                            \
  }
#define CUDA_EMU_LIBCU_ONE(name) CUDA_EMU_LIBCU(name, T, (T x), (x))
#define CUDA_EMU_LIBCU_TWO(name) CUDA_EMU_LIBCU(name, T, (T x, T y), (x, y))
#define CUDA_EMU_LIBCU_WHOLE(name, R) CUDA_EMU_LIBCU(name, R, (T x), (x))
#define CUDA_EMU_LIBCU_TIMES(name, N) CUDA_EMU_LIBCU(name, T, (T x, N n), (x, n))
CUDA_EMU_LIBCU_ONE(ceil)
CUDA_EMU_LIBCU_ONE(floor)
CUDA_EMU_LIBCU_ONE(trunc)
CUDA_EMU_LIBCU_ONE(round)
CUDA_EMU_LIBCU_ONE(rint)
CUDA_EMU_LIBCU_ONE(nearbyint)
CUDA_EMU_LIBCU_ONE(sqrt)
CUDA_EMU_LIBCU_ONE(cbrt)
CUDA_EMU_LIBCU_ONE(exp)
CUDA_EMU_LIBCU_ONE(exp2)
CUDA_EMU_LIBCU_AS(expm1, cuda_emu_libcu_13_5::expm1, T, (T x), (x))
CUDA_EMU_LIBCU_ONE(log)
CUDA_EMU_LIBCU_ONE(log2)
CUDA_EMU_LIBCU_ONE(log10)
CUDA_EMU_LIBCU_ONE(log1p)
CUDA_EMU_LIBCU_ONE(sin)
CUDA_EMU_LIBCU_ONE(cos)
CUDA_EMU_LIBCU_ONE(tan)
CUDA_EMU_LIBCU_ONE(asin)
CUDA_EMU_LIBCU_ONE(acos)
CUDA_EMU_LIBCU_ONE(atan)
CUDA_EMU_LIBCU_ONE(sinh)
CUDA_EMU_LIBCU_ONE(cosh)
CUDA_EMU_LIBCU_ONE(tanh)
CUDA_EMU_LIBCU_ONE(asinh)
CUDA_EMU_LIBCU_ONE(acosh)
CUDA_EMU_LIBCU_ONE(atanh)
CUDA_EMU_LIBCU_AS(erf, cuda_emu_libcu_13_5::erf, T, (T x), (x))
CUDA_EMU_LIBCU_ONE(erfc)
CUDA_EMU_LIBCU_ONE(lgamma)
CUDA_EMU_LIBCU_ONE(tgamma)
CUDA_EMU_LIBCU_ONE(fabs)
CUDA_EMU_LIBCU_TWO(pow)
CUDA_EMU_LIBCU_TWO(atan2)
CUDA_EMU_LIBCU_TWO(hypot)
CUDA_EMU_LIBCU_TWO(fmod)
CUDA_EMU_LIBCU_TWO(remainder)
CUDA_EMU_LIBCU_TWO(fdim)
CUDA_EMU_LIBCU_TWO(fmax)
CUDA_EMU_LIBCU_TWO(fmin)
CUDA_EMU_LIBCU_TWO(nextafter)
CUDA_EMU_LIBCU_WHOLE(lround, long)
CUDA_EMU_LIBCU_WHOLE(llround, long long)
CUDA_EMU_LIBCU_WHOLE(lrint, long)
CUDA_EMU_LIBCU_WHOLE(llrint, long long)
CUDA_EMU_LIBCU_TIMES(ldexp, int)
CUDA_EMU_LIBCU_TIMES(scalbn, int)
CUDA_EMU_LIBCU_TIMES(scalbln, long)
CUDA_EMU_LIBCU(fma, T, (T x, T y, T z), (x, y, z))
CUDA_EMU_LIBCU(frexp, T, (T x, int* n), (x, n))
CUDA_EMU_LIBCU(modf, T, (T x, T* whole), (x, whole))
CUDA_EMU_LIBCU(remquo, T, (T x, T y, int* n), (x, y, n))
#undef CUDA_EMU_LIBCU_TIMES
#undef CUDA_EMU_LIBCU_WHOLE
#undef CUDA_EMU_LIBCU_TWO
#undef CUDA_EMU_LIBCU_ONE
#undef CUDA_EMU_LIBCU
#undef CUDA_EMU_LIBCU_AS

template <class T> void cuda_emu_libcu_sincos(T x, T* s, T* c) {
  if (emu::cccl::in_kernel()) return cuda_emu_sincos(x, s, c);
  if constexpr (sizeof(T) == 4) __builtin_sincosf(x, s, c);
  else __builtin_sincos(x, s, c);
}

#endif
