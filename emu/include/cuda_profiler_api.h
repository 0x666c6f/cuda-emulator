// SPDX-License-Identifier: Apache-2.0
// CUDA's calls for a profiler that is attached to the program. None is attached here, and then both succeed and do nothing, as on a GB10
#ifndef __CUDA_PROFILER_H__
#define __CUDA_PROFILER_H__
#include "cuda_runtime_api.h"
#ifdef __cplusplus
extern "C" {
#endif
extern cudaError_t CUDARTAPI cudaProfilerStart(void);
extern cudaError_t CUDARTAPI cudaProfilerStop(void);
#ifdef __cplusplus
}
#endif
#endif
