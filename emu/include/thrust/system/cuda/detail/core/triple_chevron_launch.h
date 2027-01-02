// SPDX-License-Identifier: Apache-2.0
// In front of the file of this name in Thrust, where CUB and Thrust launch their kernels. Behind cccl.h the launch goes to the emulator, and without it to CCCL's own file.
#ifndef CUDA_EMU_TRIPLE_CHEVRON_LAUNCH_H
#define CUDA_EMU_TRIPLE_CHEVRON_LAUNCH_H

#ifndef CUDA_EMU_CCCL
#include_next <thrust/system/cuda/detail/core/triple_chevron_launch.h>
#else
#include_next <thrust/detail/config.h>  // both lines name files of CCCL, whose folder comes later

extern "C" [[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);

THRUST_NAMESPACE_BEGIN
namespace cuda_cub::detail {
struct triple_chevron {
  dim3 const grid, block;
  size_t const shared_mem;
  bool const dependent_launch;
  cudaStream_t const stream;

  triple_chevron(dim3 grid, dim3 block, size_t shared_mem = 0, cudaStream_t stream = nullptr, bool dependent_launch = false)
      : grid(grid), block(block), shared_mem(shared_mem), dependent_launch(dependent_launch), stream(stream) {}

  template <class K, class... Args>
  cudaError_t doit(K kernel, Args const&... args) const {
    if (::emu::cccl::in_kernel()) return cudaErrorNotSupported;  // as with nvcc without -rdc=true
    if (!(grid.x && grid.y && grid.z && block.x && block.y && block.z)) {  // some algorithms of CUB launch for no elements too, and give their caller the error
      ::emu::rt::set_last_error(cudaErrorInvalidValue);
      return cudaErrorInvalidValue;
    }
    if (!cuda_emu_names_launch_memory) {  // tools/shared_memory.py has not named the memory of the launch
      alignas(128) static thread_local unsigned char memory[101376 + 4096];
      ::emu::shared_region(memory, sizeof memory);
    }
    ::emu::run_grid(grid, block, shared_mem, [&] { kernel(args...); });
    return cudaSuccess;
  }
};
}  // namespace cuda_cub::detail
THRUST_NAMESPACE_END
#endif
#endif
