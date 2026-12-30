// SPDX-License-Identifier: Apache-2.0
// NVRTC is a compiler for the host, so it is that of a toolkit: it gives PTX, and cuModuleLoadData() takes that. docs/PTX_MODULES.md
#ifndef CUDA_EMU_NVRTC
#error "nvrtc.h is part of a CUDA toolkit: set CUDA_EMULATOR_NVCC to its nvcc"
#endif
#include CUDA_EMU_NVRTC
// Machine code of a GPU has no meaning here. A program that asks for it gets the PTX of the same compilation, and the driver's functions of the emulator take that in its place.
#ifndef CUDA_EMU_NVRTC_CUBIN
#define CUDA_EMU_NVRTC_CUBIN
#define nvrtcGetCUBINSize nvrtcGetPTXSize
#define nvrtcGetCUBIN nvrtcGetPTX
#endif
