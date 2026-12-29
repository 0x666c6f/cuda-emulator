// SPDX-License-Identifier: Apache-2.0
// In place of the header of this name in libcu++, which is inline PTX: shfl.sync.b32 in its four modes, with and without the predicate.
#ifndef CUDA_EMU_CCCL_SHFL_SYNC_H
#define CUDA_EMU_CCCL_SHFL_SYNC_H

#include "../../../../cccl_warp.h"
#include_next <cuda/std/bit>
#include_next <cuda/std/cstdint>
#include <cuda/__ptx/instructions/get_sreg.h>
#include_next <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_PTX

#define CUDA_EMU_CCCL_SHUFFLE(name, mode)                                                                                                             \
  template <typename _Tp>                                                                                                                             \
  [[nodiscard]] static inline _Tp name(_Tp __data, bool& __pred, uint32_t __offset, uint32_t __clamp_segmask, uint32_t __lane_mask) noexcept {         \
    static_assert(sizeof(_Tp) == 4, "shfl.sync only accepts 4-byte data types");                                                                      \
    const uint32_t __word = ::cuda::std::bit_cast<uint32_t>(__data);                                                                                  \
    return ::cuda::std::bit_cast<_Tp>(::emu::cccl::shuffle_sync(::emu::cccl::Shuffle::mode, __lane_mask, __word, __offset, __clamp_segmask, __pred));  \
  }                                                                                                                                                   \
  template <typename _Tp>                                                                                                                             \
  [[nodiscard]] static inline _Tp name(_Tp __data, uint32_t __offset, uint32_t __clamp_segmask, uint32_t __lane_mask) noexcept {                       \
    bool __pred;                                                                                                                                      \
    return ::cuda::ptx::name(__data, __pred, __offset, __clamp_segmask, __lane_mask);                                                                 \
  }
CUDA_EMU_CCCL_SHUFFLE(shfl_sync_idx, index)
CUDA_EMU_CCCL_SHUFFLE(shfl_sync_up, up)
CUDA_EMU_CCCL_SHUFFLE(shfl_sync_down, down)
CUDA_EMU_CCCL_SHUFFLE(shfl_sync_bfly, butterfly)
#undef CUDA_EMU_CCCL_SHUFFLE

_CCCL_END_NAMESPACE_CUDA_PTX

#include_next <cuda/std/__cccl/epilogue.h>

#endif
