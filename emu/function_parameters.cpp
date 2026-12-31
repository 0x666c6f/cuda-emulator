// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "runtime_state.h"
#include <cuda.h>

extern "C" cudaError_t CUDARTAPI cudaFuncGetParamInfo(
    const void* func, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
  using emu::rt::record_error;
  if (emu::launching() || emu::rt::in_host_callback())
    return record_error(cudaErrorNotPermitted);

  const auto kernel = static_cast<cudaKernel_t>(const_cast<void*>(func));
  CUlibrary library = nullptr;
  // Host-entry handles without library metadata have no recorded parameter layout.
  if (cuKernelGetLibrary(&library, kernel) != CUDA_SUCCESS || !library)
    return record_error(cudaErrorInvalidValue);

  // The metadata query validates the index before writing either output.
  if (cuKernelGetParamInfo(kernel, paramIndex, paramOffset, paramSize) != CUDA_SUCCESS)
    return record_error(cudaErrorInvalidValue);
  return cudaSuccess;
}
