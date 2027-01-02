// SPDX-License-Identifier: Apache-2.0
// Deferred cuda::memcpy_async copies attached to a cuda::barrier.
// Each copy poisons its destination with 0xA5 when issued and commits when a wait or successful try_wait observes phase completion.
#ifndef CUDA_EMU_CCCL_MEMCPY_ASYNC_H
#define CUDA_EMU_CCCL_MEMCPY_ASYNC_H

#include "cuda_emu.h"
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vector>

namespace emu {
namespace cccl {

struct BarrierCopy {
  const void* barrier;
  void* dst;
  const void* src;
  size_t bytes;
};

struct BarrierCopyState {
  std::mutex mu;
  std::vector<BarrierCopy> pending;
  size_t count = 0;
};

inline BarrierCopyState& barrier_copies() {
  static BarrierCopyState state;
  return state;
}

inline void sync_barrier_copy(size_t group_rank, void* dst, const void* src, size_t bytes) {
  if (group_rank != 0 || bytes == 0) return;
  if (B.cur && races_store) races_store(dst, bytes);
  memcpy(dst, src, bytes);
}

inline void defer_barrier_copy(const void* barrier, size_t group_rank, void* dst, const void* src, size_t bytes) {
  if (group_rank != 0 || bytes == 0) return;
  if (B.cur && races_store) races_store(dst, bytes);
#ifdef CUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY
  memcpy(dst, src, bytes);
  return;
#endif
  memset(dst, 0xA5, bytes);
  auto& s = barrier_copies();
  std::lock_guard<std::mutex> lock(s.mu);
  s.pending.push_back({barrier, dst, src, bytes});
  __atomic_store_n(&s.count, s.pending.size(), __ATOMIC_RELEASE);
}

inline void commit_barrier_copies(const void* barrier) {
  auto& s = barrier_copies();
  if (__atomic_load_n(&s.count, __ATOMIC_ACQUIRE) == 0) return;
  std::vector<BarrierCopy> ready;
  {
    std::lock_guard<std::mutex> lock(s.mu);
    size_t keep = 0;
    for (const BarrierCopy& c : s.pending) {
      if (c.barrier == barrier) {
        ready.push_back(c);
      } else {
        s.pending[keep++] = c;
      }
    }
    s.pending.resize(keep);
    __atomic_store_n(&s.count, s.pending.size(), __ATOMIC_RELEASE);
  }
  for (const BarrierCopy& c : ready) {
    if (B.cur && races_store) races_store(c.dst, c.bytes);
    memcpy(c.dst, c.src, c.bytes);
  }
}

}  // namespace cccl
}  // namespace emu

#endif
