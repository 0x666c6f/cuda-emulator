// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_GB10_SMEM_H
#define CUDA_EMULATOR_PTX_GB10_SMEM_H

#include "cuda_emu.h"

namespace emu::ptx {

// Kernel metadata stays on the thread running this launch. It records
// cudaFuncAttributes::sharedSizeBytes from the compiled GB10 kernel.
struct StaticSharedBytes {
  uint32_t bytes;
};
inline thread_local const StaticSharedBytes* active_static_shared = nullptr;

inline void run_grid_with_static_shared(dim3 grid, dim3 block, size_t dynamic,
                                       uint32_t fixed, std::function<void()> body) {
  constexpr uint32_t limit = 101376;
  if (active_static_shared) stop("nested launch with GB10 static shared-memory metadata");
  if (fixed > limit || dynamic > limit - fixed) stop("GB10 shared-memory allocation exceeds launch limit");
  const StaticSharedBytes metadata{fixed};
  struct Clear { ~Clear() { active_static_shared = nullptr; } } clear;
  active_static_shared = &metadata;
  run_grid(grid, block, dynamic, std::move(body));
}

inline uint32_t gb10_shared_bytes(const char* opcode) {
  running_lane();
  if (!active_static_shared) stop(opcode);
  return active_static_shared->bytes + uint32_t(B.sm_size);
}

inline uint32_t gb10_total_shared_bytes() {
  return (gb10_shared_bytes("mov total_smem_size: missing GB10 static shared-memory metadata") + 127u) & ~127u;
}

inline uint32_t gb10_aggregate_shared_bytes() {
  return gb10_shared_bytes("mov aggr_smem_size: missing GB10 static shared-memory metadata") + 1024u;
}

}  // namespace emu::ptx

#endif
