// SPDX-License-Identifier: Apache-2.0
// In front of the file of this name in libcu++, which declares the classes of <cooperative_groups.h> where NVIDIA's header has them, in a namespace inside. Behind cccl.h they are the emulator's.
// Without it this is libcu++'s own file.
#ifndef CUDA_EMU_GROUP_TRAITS_H
#define CUDA_EMU_GROUP_TRAITS_H

#ifndef CUDA_EMU_CCCL
#include_next <cuda/__memcpy_async/group_traits.h>
#else
#include_next <cuda/std/__cccl/prologue.h>  // a file of libcu++, whose folder comes later

namespace cooperative_groups {
class thread_block;
template <unsigned N, class Parent>
class thread_block_tile;
}  // namespace cooperative_groups

_CCCL_BEGIN_NAMESPACE_CUDA
template <class Group>
inline constexpr bool is_thread_block_group_v = false;
template <>
inline constexpr bool is_thread_block_group_v<::cooperative_groups::thread_block> = true;
template <class Group>
inline constexpr bool is_warp_group_v = false;
template <class Parent>
inline constexpr bool is_warp_group_v<::cooperative_groups::thread_block_tile<32, Parent>> = true;
_CCCL_END_NAMESPACE_CUDA

#include_next <cuda/std/__cccl/epilogue.h>
#endif
#endif
