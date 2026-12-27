// SPDX-License-Identifier: Apache-2.0
#pragma once
#define SPK_L2HINT_K06 0
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>
#include "launch_ex.h"
#include <type_traits>
#include <vector>
extern std::vector<uintptr_t> trace;
extern void check_stage();
namespace {
alignas(128) thread_local uint32_t smem[32768];
alignas(128) thread_local float sum_s[32768];
struct RedP;
#undef spk_launch
template<bool alone, class... K, class... A>
void tracked(SpkRt* rt, void (*fn)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  const size_t stage = trace.size();
  constexpr unsigned grid_x[] = {8, 8, 1};
  constexpr unsigned block_x[] = {128, 128, 256};
  constexpr size_t shared[] = {4*(256+512+512+22), 4*(256+512+128+22), 4*(768+8)};
  if (stage>=3 || alone!=(stage<2) || grid.x!=grid_x[stage] || grid.y!=1 || grid.z!=1 ||
      block.x!=block_x[stage] || block.y!=1 || block.z!=1 || bytes!=shared[stage])
    emu::stop("unexpected launch configuration");
  trace.push_back(reinterpret_cast<uintptr_t>(fn));
  if constexpr (std::is_same_v<void(K...),void(RedP)>) emu::shared_region(sum_s, sizeof sum_s);
  else emu::shared_region(smem, sizeof smem);
  if constexpr (alone) spk_launch_alone(rt, fn, grid, block, bytes, args...);
  else spk_launch(rt, fn, grid, block, bytes, args...);
  check_stage();
}
#define spk_launch tracked<false>
#define spk_launch_alone tracked<true>
}
