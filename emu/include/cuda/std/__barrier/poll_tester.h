// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++. Commits deferred cuda::memcpy_async copies when a wait or try_wait observes phase completion.
#ifndef __CUDA_STD___BARRIER_POLL_TESTER_H
#define __CUDA_STD___BARRIER_POLL_TESTER_H

#include "../../../../cccl_memcpy_async.h"
#include_next <cuda/std/detail/__config>
#include_next <cuda/std/__utility/move.h>
#include_next <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Barrier>
class __barrier_poll_tester_phase {
  _Barrier const* __this;
  typename _Barrier::arrival_token __phase;

public:
  _CCCL_HOST_DEVICE_API inline __barrier_poll_tester_phase(
    _Barrier const* __this_, typename _Barrier::arrival_token&& __phase_)
      : __this(__this_), __phase(::cuda::std::move(__phase_)) {}

  [[nodiscard]] _CCCL_HOST_DEVICE_API inline bool operator()() const {
    if (__this->__try_wait(__phase)) {
      ::emu::cccl::commit_barrier_copies(static_cast<const void*>(__this));
      return true;
    }
    return false;
  }
};

template <class _Barrier>
class __barrier_poll_tester_parity {
  _Barrier const* __this;
  bool __parity;

public:
  _CCCL_HOST_DEVICE_API inline __barrier_poll_tester_parity(_Barrier const* __this_, bool __parity_)
      : __this(__this_), __parity(__parity_) {}

  [[nodiscard]] _CCCL_HOST_DEVICE_API inline bool operator()() const {
    if (__this->__try_wait_parity(__parity)) {
      ::emu::cccl::commit_barrier_copies(static_cast<const void*>(__this));
      return true;
    }
    return false;
  }
};

template <class _Barrier>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline bool
__call_try_wait(const _Barrier& __b, typename _Barrier::arrival_token&& __phase) {
  if (__b.__try_wait(::cuda::std::move(__phase))) {
    ::emu::cccl::commit_barrier_copies(static_cast<const void*>(&__b));
    return true;
  }
  return false;
}

template <class _Barrier>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline bool __call_try_wait_parity(const _Barrier& __b, bool __parity) {
  if (__b.__try_wait_parity(__parity)) {
    ::emu::cccl::commit_barrier_copies(static_cast<const void*>(&__b));
    return true;
  }
  return false;
}

_CCCL_END_NAMESPACE_CUDA_STD

#include_next <cuda/std/__cccl/epilogue.h>

#endif
