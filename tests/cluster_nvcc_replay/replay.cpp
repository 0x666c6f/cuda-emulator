// SPDX-License-Identifier: Apache-2.0
// Unchanged-source cluster replay compiled with `-include nvcc.h` from an installed
// cuda_emulator package (no CUDA_EMU_ENABLE_CLUSTER or cuda_builtins.h here).
#include "launch_ex.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"

alignas(128) thread_local uint32_t smem[(20 * 1024 + 4096) / 4];

struct Cpu {
  std::vector<std::unique_ptr<uint4[]>> memory;
  uint32_t* buffer(size_t words) {
    memory.emplace_back(new uint4[words / 4 + 1]());
    return &memory.back()[0].x;
  }
  template <class... P, class... A>
  void launch(void (*kernel)(P...), Shape3 grid, uint32_t threads, size_t bytes, Shape3 cluster, A... args) {
    emu::non_portable_clusters(kernel, true);
    cudaLaunchAttribute at[2] = {};
    at[0].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[0].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
    at[1].id = cudaLaunchAttributeClusterDimension;
    at[1].val.clusterDim.x = cluster.x, at[1].val.clusterDim.y = cluster.y, at[1].val.clusterDim.z = cluster.z;
    // Named field assignment verifies nvcc.h's non-macro gridDim/blockDim objects work with launch_ex.h.
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(grid.x, grid.y, grid.z);
    c.blockDim = dim3(threads, 1, 1);
    c.dynamicSmemBytes = bytes;
    c.attrs = at;
    c.numAttrs = cluster.x ? 2u : 0u;
    cudaLaunchKernelEx(&c, kernel, args...);
  }
};

int main(int count, char** args) {
  if (count != 4) return 2;
  const auto region = [] { emu::shared_region(smem, sizeof smem); };
  region();
  emu::B.rng = strtoull(args[3], nullptr, 10);
  emu::blocks_together(uint32_t(atoi(args[2])), region);
  Cpu cpu;
  const auto results = all_cases(cpu);
  return !write(args[1], results);
}
