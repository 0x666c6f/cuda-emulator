// SPDX-License-Identifier: Apache-2.0
// Between this and cccl_device_end.h, a header of libcu++ that is only for device code is read as nvcc reads it for a GB10, with the warp instructions of cccl_warp.h.
// Everything that it includes has to be there before, or it would be read in this way too. No include guard: it goes around each such header.
#pragma push_macro("_CCCL_CUDA_COMPILATION")
#pragma push_macro("__cccl_ptx_isa")
#pragma push_macro("_CCCL_BUILTIN_CLEAR_PADDING")
#pragma push_macro("NV_IF_TARGET")
#pragma push_macro("NV_IF_ELSE_TARGET")
#pragma push_macro("__activemask")
#pragma push_macro("__ballot_sync")
#pragma push_macro("__match_any_sync")
#pragma push_macro("__match_all_sync")
#undef _CCCL_CUDA_COMPILATION
#undef __cccl_ptx_isa
#undef _CCCL_BUILTIN_CLEAR_PADDING  // nor has nvcc it for device code behind GCC, so a match refuses the same types
#undef NV_IF_TARGET
#undef NV_IF_ELSE_TARGET
#undef __activemask
#undef __ballot_sync
#undef __match_any_sync
#undef __match_all_sync
#define _CCCL_CUDA_COMPILATION() 1
#define __cccl_ptx_isa 600ULL
#define CUDA_EMU_CCCL_BARE(...) __VA_ARGS__
#define NV_IF_TARGET(...)  // only an assertion that all lanes have one offset, which cccl_warp.h always looks at
#define NV_IF_ELSE_TARGET(condition, yes, no) CUDA_EMU_CCCL_BARE yes
#define __activemask emu::cccl::active_lanes
#define __ballot_sync emu::cccl::ballot
#define __match_any_sync emu::cccl::match_any
#define __match_all_sync emu::cccl::match_all
