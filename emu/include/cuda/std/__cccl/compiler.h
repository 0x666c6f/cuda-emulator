// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++, which a build with the toolkit or CCCL on its include path has behind the emulator's. The emulator defines __CUDA_ARCH__, as
// nvcc does for device code, and libcu++ then leaves out its functions for the host, which are the ones that a host compiler needs. Nothing else of libcu++ is replaced.
#ifndef CUDA_EMU_CCCL_COMPILER_H
#define CUDA_EMU_CCCL_COMPILER_H

#if !__has_include_next(<cuda/std/__cccl/compiler.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl, or libcudacxx/include of CCCL, behind the emulator's include"
#endif
#include_next <cuda/std/__cccl/compiler.h>

#ifndef __CUDACC__
#undef _CCCL_HOST_COMPILATION
#define _CCCL_HOST_COMPILATION() 1
#endif

#endif
