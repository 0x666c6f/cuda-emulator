// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++. Defers copies to the barrier instead of copying eagerly on the host.
#ifndef _CUDA___MEMCPY_ASYNC_MEMCPY_ASYNC_BARRIER_H_
#define _CUDA___MEMCPY_ASYNC_MEMCPY_ASYNC_BARRIER_H_

#include "../../../cccl_memcpy_async.h"
#include_next <cuda/std/detail/__config>
#include_next <cuda/__barrier/async_contract_fulfillment.h>
#include_next <cuda/__barrier/barrier.h>
#include_next <cuda/__barrier/barrier_block_scope.h>
#include_next <cuda/__barrier/barrier_thread_scope.h>
#include_next <cuda/__memcpy_async/completion_mechanism.h>
#include_next <cuda/__memcpy_async/dispatch_memcpy_async.h>
#include_next <cuda/__memcpy_async/is_local_smem_barrier.h>
#include_next <cuda/__memcpy_async/memcpy_completion.h>
#include_next <cuda/__memcpy_async/try_get_barrier_handle.h>
#include_next <cuda/__memory/aligned_size.h>
#include_next <cuda/__type_traits/is_trivially_copyable.h>
#include_next <cuda/std/__atomic/scopes.h>
#include_next <cuda/std/__type_traits/is_same.h>
#include_next <cuda/std/cstddef>
#include_next <cuda/std/cstdint>
#include_next <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

struct __single_thread_group {
  _CCCL_HOST_DEVICE_API inline void sync() const {}
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::size_t size() const { return 1; }
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::size_t thread_rank() const { return 0; }
};

template <typename _Group, class _Tp, typename _Size, thread_scope _Sco, typename _CompF>
_CCCL_HOST_DEVICE_API inline async_contract_fulfillment __memcpy_async_barrier(
  _Group const& __group, _Tp* __destination, _Tp const* __source, _Size __size, barrier<_Sco, _CompF>& __barrier) {
  static_assert(::cuda::is_trivially_copyable_v<_Tp>, "memcpy_async requires a trivially copyable type");
  if constexpr (::cuda::std::is_same_v<_CompF, ::cuda::std::__empty_completion>) {
    ::emu::cccl::defer_barrier_copy(
      static_cast<const void*>(&__barrier),
      static_cast<size_t>(__group.thread_rank()),
      reinterpret_cast<void*>(__destination),
      reinterpret_cast<const void*>(__source),
      static_cast<size_t>(__size));
    return async_contract_fulfillment::async;
  } else {
    ::emu::cccl::sync_barrier_copy(
      static_cast<size_t>(__group.thread_rank()),
      reinterpret_cast<void*>(__destination),
      reinterpret_cast<const void*>(__source),
      static_cast<size_t>(__size));
    return async_contract_fulfillment::none;
  }
}

_CCCL_END_NAMESPACE_CUDA

#include_next <cuda/std/__cccl/epilogue.h>

#endif
