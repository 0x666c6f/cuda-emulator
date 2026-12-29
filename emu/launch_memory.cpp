// SPDX-License-Identifier: Apache-2.0
/* The shared memory of a launch for kernels that name it as `extern __shared__ T s[];`. The flags of tools/shared_memory.py make each such name this memory, and
 * cuda_emu_names_launch_memory the function below, which is how a launch knows. Each host thread has its own, as it runs one block at a time. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "cuda_runtime.h"
#include <new>
#include <vector>

extern "C" {
extern thread_local unsigned char cuda_emu_launch_memory[];
alignas(128) thread_local unsigned char cuda_emu_launch_memory[101376 + 4096];  // the most that a block of the device may have, and the guard behind it

void* cuda_emu_launch_memory_here(size_t* bytes) {
  *bytes = sizeof(cuda_emu_launch_memory);
  return cuda_emu_launch_memory;
}
}

namespace {

struct LaunchConfiguration {
  dim3 grid;
  dim3 block;
  size_t shared;
  cudaStream_t stream;
};

thread_local std::vector<LaunchConfiguration> launch_configurations;

}  // namespace

extern "C" unsigned CUDARTAPI __cudaPushCallConfiguration(
    dim3 grid, dim3 block, size_t shared, CUstream_st* stream) {
  try {
    launch_configurations.push_back({grid, block, shared, stream});
  } catch (const std::bad_alloc&) {
    return cudaErrorMemoryAllocation;
  }
  return cudaSuccess;
}

extern "C" cudaError_t CUDARTAPI __cudaPopCallConfiguration(
    dim3* grid, dim3* block, size_t* shared, void* stream) {
  if (launch_configurations.empty()) return cudaErrorMissingConfiguration;
  if (!grid || !block || !shared || !stream) return cudaErrorInvalidValue;

  const auto config = launch_configurations.back();
  launch_configurations.pop_back();
  *grid = config.grid;
  *block = config.block;
  *shared = config.shared;
  *static_cast<cudaStream_t*>(stream) = config.stream;
  return cudaSuccess;
}
