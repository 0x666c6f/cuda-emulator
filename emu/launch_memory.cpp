// SPDX-License-Identifier: Apache-2.0
/* The shared memory of a launch for kernels that name it as `extern __shared__ T s[];`. The flags of tools/shared_memory.py make each such name this memory, and
 * cuda_emu_names_launch_memory the function below, which is how a launch knows. Each host thread has its own, as it runs one block at a time. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "launch_ex.h"
#include "runtime_state.h"
#include <new>

#undef cudaLaunchKernel
#include <vector>

extern "C" {
[[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);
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

namespace emu {

thread_local BasicLaunchBinding* BasicLaunchBinding::current_ = nullptr;

BasicLaunchBinding::BasicLaunchBinding(const void* kernel, Invoke invoke)
    : kernel_(kernel), invoke_(invoke), previous_(current_) {
  current_ = this;
}

BasicLaunchBinding::~BasicLaunchBinding() { current_ = previous_; }

BasicLaunchBinding::Invoke BasicLaunchBinding::find(const void* kernel) {
  for (auto* binding = current_; binding; binding = binding->previous_)
    if (binding->kernel_ == kernel) return binding->invoke_;
  return nullptr;
}

}  // namespace emu

namespace {

// Default dynamic-memory and dimension limits from the GB10 launch validator.
// Bound each block factor before multiplying so the product fits unsigned int.
bool valid_basic_launch(dim3 grid, dim3 block, size_t shared) {
  return grid.x && grid.y && grid.z &&
         grid.x <= 0x7fffffffu && grid.y <= 65535 && grid.z <= 65535 &&
         block.x && block.y && block.z &&
         block.x <= 1024 && block.y <= 1024 && block.z <= 64 &&
         block.x * block.y * block.z <= 1024 && shared <= 49152;
}

cudaError_t launch_basic(const void* func, dim3 grid, dim3 block, void** args,
                        size_t shared, cudaStream_t stream) {
  using emu::rt::record_error;
  if (emu::launching() || emu::rt::in_host_callback())
    return record_error(cudaErrorNotPermitted);
  if (const auto* types = emu::rt::kernel_types; types && func && !emu::BasicLaunchBinding::find(func)) {
    const cudaKernelNodeParams node{const_cast<void*>(func), grid, block, unsigned(shared), args, nullptr};
    if (!types->known(func)) return record_error(cudaErrorInvalidResourceHandle);  // so a GB10
    bool recorded = false;
    if (const cudaError_t e = emu::rt::record_kernel(stream, node, &recorded); e || recorded) return record_error(e);
    if (const cudaError_t e = shared > 101376 ? cudaErrorInvalidValue : types->check(node)) return record_error(e);
    types->run(node);
    return cudaSuccess;
  }
  if (!valid_basic_launch(grid, block, shared))
    return record_error(cudaErrorInvalidValue);
  if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
    const auto status = emu::rt::validate_stream(stream);
    return record_error(status == cudaSuccess ? cudaErrorNotSupported : status);
  }
  const auto invoke = func ? emu::BasicLaunchBinding::find(func) : nullptr;
  if (!invoke) return record_error(cudaErrorInvalidDeviceFunction);
  // The compiler's shared-memory adapter supplies this region when present.
  // Supply the same backing for standalone host consumers without the adapter.
  if (!cuda_emu_names_launch_memory && !emu::B.sm) {
    size_t capacity = 0;
    void* memory = cuda_emu_launch_memory_here(&capacity);
    emu::shared_region(memory, capacity);
  }
  if (!cuda_emu_names_launch_memory && emu::B.sm_cap < shared + 4096)
    return record_error(cudaErrorNotSupported);
  return record_error(invoke(func, grid, block, shared, args));
}

}  // namespace

extern "C" cudaError_t CUDARTAPI cudaLaunchKernel(
    const void* func, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
  return launch_basic(func, grid, block, args, shared, stream);
}

extern "C" cudaError_t CUDARTAPI cudaLaunchKernel_ptsz(
    const void* func, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
  return launch_basic(func, grid, block, args, shared, stream ? stream : cudaStreamPerThread);
}
