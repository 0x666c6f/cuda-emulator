// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cccl/compiler.h> in libcu++. Behind nvcc.h (CUDA_EMU_NVCC),
// __CUDACC__ and __NVCC__ are defined for unchanged .cu source; temporarily hide them
// while CCCL detects compiler mode and enable host compilation. Non-nvcc.h builds are
// left untouched.
#ifndef CUDA_EMU_CCCL_COMPILER_H
#define CUDA_EMU_CCCL_COMPILER_H

#if !__has_include_next(<cuda/std/__cccl/compiler.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#ifdef CUDA_EMU_NVCC
#pragma push_macro("__CUDACC__")
#pragma push_macro("__NVCC__")
#undef __CUDACC__
#undef __NVCC__
#endif

#include_next <cuda/std/__cccl/compiler.h>

#ifdef CUDA_EMU_NVCC
#pragma pop_macro("__NVCC__")
#pragma pop_macro("__CUDACC__")
#undef _CCCL_HOST_COMPILATION
#define _CCCL_HOST_COMPILATION() 1
#ifdef CUDA_EMU_CCCL  // device code too, as with nvc++. <nv/target> has the choice at run time
#undef _CCCL_CUDA_COMPILATION
#define _CCCL_CUDA_COMPILATION() 1
#undef _CCCL_DEVICE_COMPILATION
#define _CCCL_DEVICE_COMPILATION() 1
#undef _CCCL_CUDA_COMPILER_NVHPC
#define _CCCL_CUDA_COMPILER_NVHPC() (26, 1)
#undef _CCCL_CUDACC
#define _CCCL_CUDACC() (__CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__)
#undef _CCCL_PRAGMA_UNROLL  // of a template's parameter, which g++ does not take
#define _CCCL_PRAGMA_UNROLL(N)
#undef _CCCL_PRAGMA_UNROLL_FULL
#define _CCCL_PRAGMA_UNROLL_FULL()
#endif
#endif

#endif
