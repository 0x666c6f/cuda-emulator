// SPDX-License-Identifier: Apache-2.0
// In place of the toolkit's header of this name: threadIdx, blockIdx, blockDim, gridDim and warpSize, which are there without it.
#pragma once
#include "cuda_runtime.h"

#define __cudaGet_threadIdx() threadIdx
#define __cudaGet_blockIdx() blockIdx
#define __cudaGet_blockDim() blockDim
#define __cudaGet_gridDim() gridDim
#define __cudaGet_warpSize() warpSize
