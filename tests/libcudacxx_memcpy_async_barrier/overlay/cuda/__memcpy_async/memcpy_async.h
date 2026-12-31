// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++, which hides the barrier overloads behind _CCCL_CUDA_COMPILATION().
#ifndef CUDA_EMU_CCCL_MEMCPY_ASYNC_WRAP_H
#define CUDA_EMU_CCCL_MEMCPY_ASYNC_WRAP_H

#include_next <cuda/std/detail/__config>
#include_next <cuda/__barrier/async_contract_fulfillment.h>
#include_next <cuda/__barrier/barrier.h>
#include_next <cuda/__barrier/barrier_block_scope.h>
#include_next <cuda/__barrier/barrier_thread_scope.h>
#include_next <cuda/__memcpy_async/check_preconditions.h>
#include <cuda/__memcpy_async/memcpy_async_barrier.h>
#include_next <cuda/__memory/aligned_size.h>
#include_next <cuda/std/__atomic/scopes.h>
#include_next <cuda/std/__type_traits/void_t.h>
#include_next <cuda/std/cstddef>
#include_next <cuda/std/cstdint>

#pragma push_macro("_CCCL_CUDA_COMPILATION")
#undef _CCCL_CUDA_COMPILATION
#define _CCCL_CUDA_COMPILATION() 1
#include_next <cuda/__memcpy_async/memcpy_async.h>
#pragma pop_macro("_CCCL_CUDA_COMPILATION")

#endif
