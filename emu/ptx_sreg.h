// SPDX-License-Identifier: Apache-2.0
// Special-register reads (PTX ISA 9.5 Section 10) for tools/inline_ptx.py (outside API 1).
#ifndef CUDA_EMULATOR_PTX_SREG_H
#define CUDA_EMULATOR_PTX_SREG_H

#include <atomic>
#include <chrono>
#include "cuda_emu.h"

namespace emu::ptx::sreg {

inline uint32_t warp_id() {
  running_lane();
  return (B.cur->tid.x >> 5) % 48u;
}

inline uint32_t sm_id() {
  running_lane();
  const uint64_t linear = uint64_t(B.idx.x) + uint64_t(B.grid.x) * (uint64_t(B.idx.y) + uint64_t(B.grid.y) * uint64_t(B.idx.z));
  return uint32_t(linear % 48u);
}

inline uint64_t grid_id() {
  return ::emu::grid_id();
}

inline uint64_t global_timer() {
  running_lane();
  static std::atomic<uint64_t> last_ns{1ULL};
  const uint64_t now = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count());
  const uint64_t sample = now > 0ULL ? now : 1ULL;
  uint64_t prev = last_ns.load(std::memory_order_relaxed);
  while (true) {
    const uint64_t next = sample >= prev ? sample : prev;
    if (last_ns.compare_exchange_weak(prev, next, std::memory_order_relaxed)) return next;
  }
}

inline uint32_t global_timer_lo() { return uint32_t(global_timer()); }
inline uint32_t global_timer_hi() { return uint32_t(global_timer() >> 32); }

inline uint64_t current_graph_exec() {
  running_lane();
  return 0ULL;
}

inline uint32_t envreg(unsigned) {
  running_lane();
  return 0u;
}

inline uint32_t pm32(unsigned) {
  running_lane();
  return 0u;
}

inline uint64_t pm64(unsigned) {
  running_lane();
  return 0ULL;
}

}  // namespace emu::ptx::sreg

#endif
