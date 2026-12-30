// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/fpclassify.h> in libcu++. For g++ it takes the compiler's __builtin_fpclassify, which sees a subnormal float where a GPU with -ftz=true has 0. With CUDA_EMU_FTZ
// cuda::std::fpclassify of a subnormal float is FP_ZERO here too. A constant expression keeps FP_SUBNORMAL, as with nvcc: its front end works it out.
#ifndef CUDA_EMU_CMATH_FPCLASSIFY_H
#define CUDA_EMU_CMATH_FPCLASSIFY_H

#if !__has_include_next(<cuda/std/__cmath/fpclassify.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#ifdef CUDA_EMU_FTZ
#include <math.h>  // first, with <cmath> in it, so that their own uses of the builtin stay as they are
template <class T> constexpr int cuda_emu_ftz_fpclassify(int nan, int infinite, int normal, int subnormal, int zero, T x) {
  const int k = __builtin_fpclassify(0, 1, 2, 3, 4, x);  // it takes constants alone
  return k == 0 ? nan : k == 1 ? infinite : k == 2 ? normal : k == 3 && (sizeof x != 4 || __builtin_is_constant_evaluated()) ? subnormal : zero;
}
#define __builtin_fpclassify cuda_emu_ftz_fpclassify
#endif

#include_next <cuda/std/__cmath/fpclassify.h>

#undef __builtin_fpclassify

#endif
