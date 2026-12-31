// SPDX-License-Identifier: Apache-2.0
// In front of the file of this name in libcu++, which takes blocks out of the launch with `clusterlaunchcontrol`, in blocks of PTX that several asm statements share. Behind cccl.h the emulator
// is asked itself. Without it this is libcu++'s own file.
#ifndef CUDA_EMU_FOR_EACH_CANCELED_H
#define CUDA_EMU_FOR_EACH_CANCELED_H

#ifndef CUDA_EMU_CCCL
#include_next <cuda/__functional/for_each_canceled.h>
#else
#include_next <cuda/std/__functional/invoke.h>  // these name files of libcu++, whose folder comes later
#include_next <cuda/std/__utility/move.h>

#include "ptx_bulk.h"

#include_next <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE

/* `uf` gets the block's own index, and then that of each block which had not started and now never does. All threads call this, one of them as the leader. */
template <int Rank = 3, typename Function = void>
_CCCL_DEVICE_API void __for_each_canceled_block(bool leader, Function uf) {
  static_assert(Rank >= 1 && Rank <= 3, "ThreadBlockRank out-of-range [1, 3].");
  static_assert(::cuda::std::is_invocable_r_v<void, Function, ::dim3>, "the argument has to take a dim3");
  __shared__ uint3 first;
  __shared__ bool canceled;
  ::dim3 index(blockIdx.x, Rank >= 2 ? blockIdx.y : 1, Rank >= 3 ? blockIdx.z : 1);
  while (true) {
    ::cuda::std::invoke(uf, index);
    ::__syncthreads();
    if (leader) {
      uint3 next = {};
      canceled = ::emu::ptx::bulk::engine::cancel_cluster(next);
      first = next;
    }
    ::__syncthreads();
    if (!canceled) return;
    index = ::dim3(first.x, Rank >= 2 ? first.y : 1, Rank >= 3 ? first.z : 1);
  }
}

template <int Rank = 3, typename Function = void>
_CCCL_DEVICE_API void for_each_canceled_block(Function uf) {
  ::cuda::device::__for_each_canceled_block<Rank>(threadIdx.x == 0 && (Rank < 2 || threadIdx.y == 0) && (Rank < 3 || threadIdx.z == 0), ::cuda::std::move(uf));
}

_CCCL_END_NAMESPACE_CUDA_DEVICE

_CCCL_BEGIN_NAMESPACE_CUDA

template <int Rank = 3, typename Function = void>
CCCL_DEPRECATED_BECAUSE("Use cuda::device::for_each_canceled_block instead.")
_CCCL_DEVICE_API void for_each_canceled_block(Function uf) {
  ::cuda::device::for_each_canceled_block<Rank>(::cuda::std::move(uf));
}

_CCCL_END_NAMESPACE_CUDA

#include_next <cuda/std/__cccl/epilogue.h>
#endif
#endif
