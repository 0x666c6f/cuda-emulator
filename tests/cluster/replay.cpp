// SPDX-License-Identifier: Apache-2.0
// The same kernels in the emulator: replay OUTPUT BLOCKS SEED. The caller sets the orders of blocks and warps.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdio>
#include <string>

#include "kernels.h"

alignas(128) thread_local uint32_t smem[(20 * 1024 + 4096) / 4];

// By position: cuda_builtins.h makes macros of the names gridDim and blockDim.
struct Cpu {
  std::vector<std::unique_ptr<uint4[]>> memory;
  uint32_t* buffer(size_t words) {
    memory.emplace_back(new uint4[words / 4 + 1]());
    return &memory.back()[0].x;
  }
  template <class... P, class... A>
  void launch(void (*kernel)(P...), Shape3 grid, uint32_t threads, size_t bytes, Shape3 cluster, A... args) {
    cudaLaunchAttribute at[3] = {};
    at[0].id = cudaLaunchAttributePortableClusterSizeMode;
    at[0].val.portableClusterSizeMode = cudaLaunchPortableClusterModeAllowNonPortable;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
    at[2].id = cudaLaunchAttributeClusterDimension;
    at[2].val.clusterDim.x = cluster.x, at[2].val.clusterDim.y = cluster.y, at[2].val.clusterDim.z = cluster.z;
    const cudaLaunchConfig_t c = {dim3(grid.x, grid.y, grid.z), threads, bytes, nullptr, at, cluster.x ? 3u : 0u};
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
