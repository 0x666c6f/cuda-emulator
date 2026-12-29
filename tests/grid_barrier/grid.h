// SPDX-License-Identifier: Apache-2.0
// this_grid() with the barrier alone: CUDA's own on a device, emu::grid_arrive() and emu::grid_wait() in the emulator. Only for these tests, until grid_group has them.
#pragma once
#ifdef __NVCC__
#include <cooperative_groups.h>
using cooperative_groups::this_grid;
#else
#include "cuda_builtins.h"
struct GridBarrier {
  bool is_valid() const { return emu::cooperative(); }
  void sync() const { emu::grid_sync(); }
  uint64_t barrier_arrive() const { return emu::grid_arrive(); }
  void barrier_wait(uint64_t&& token) const { emu::grid_wait(token); }
};
inline GridBarrier this_grid() { return {}; }
#endif
