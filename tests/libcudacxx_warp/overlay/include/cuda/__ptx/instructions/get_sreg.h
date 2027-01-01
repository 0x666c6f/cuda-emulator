// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++, which reads the special registers with inline PTX and has none of them for a host compiler. Here are those of a lane.
#ifndef CUDA_EMU_CCCL_GET_SREG_H
#define CUDA_EMU_CCCL_GET_SREG_H

#include "../../../../cccl_warp.h"
#include_next <cuda/__ptx/instructions/get_sreg.h>
#include_next <cuda/std/cstdint>
#include_next <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_PTX

template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_laneid() { return ::emu::cccl::lane(); }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_eq() { return 1u << ::emu::cccl::lane(); }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_lt() { return (1u << ::emu::cccl::lane()) - 1u; }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_le() { return (2u << ::emu::cccl::lane()) - 1u; }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_ge() { return ~((1u << ::emu::cccl::lane()) - 1u); }
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t get_sreg_lanemask_gt() { return ~((2u << ::emu::cccl::lane()) - 1u); }

_CCCL_END_NAMESPACE_CUDA_PTX

#include_next <cuda/std/__cccl/epilogue.h>

#endif
