// SPDX-License-Identifier: Apache-2.0
// cuda_runtime.h as tools/emu_nvcc.py gives it to host sources: with the questions about the device, and the toolkit's names of its guards, by which programs ask whether it came
#ifndef CUDA_EMU_NVCC_CUDA_RUNTIME_H
#define CUDA_EMU_NVCC_CUDA_RUNTIME_H
#include_next <cuda_runtime.h>
#ifdef __cplusplus
#include "../../device_names.h"
#endif
#ifndef CUDA_EMU_NVCC  // it has them itself
#define __CUDA_RUNTIME_H__
#define __CUDA_RUNTIME_API_H__
#define __DRIVER_TYPES_H__
#define __VECTOR_TYPES_H__
#endif
#endif
