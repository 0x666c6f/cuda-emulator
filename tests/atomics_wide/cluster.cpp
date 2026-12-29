// SPDX-License-Identifier: Apache-2.0
// What cluster.cu found on a GB10 holds in the emulator: an atomic gives the same in the shared memory of another block of the cluster as in that of its own.
#include <stdio.h>
#include <vector>
#define CUDA_EMU_ATOMICS
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include <cuda_bf16.h>
#include "cluster.h"

alignas(256) thread_local uint8_t smem[2 * kLanes * sizeof(Word) + 4096];

int main(int argc, char** argv) {
  if (argc == 2) {
    emu::blocks_together(2, [] { emu::shared_region(smem, sizeof smem); });
    emu::run_grid(2, 32, dim3(2), 128, [&] {
      __cluster_barrier_arrive(), __cluster_barrier_wait();
      void* const there = __cluster_map_shared_rank(smem + 4 * threadIdx.x, 1);
      if (!threadIdx.x && !__clusterRelativeBlockRank()) strcmp(argv[1], "atomics_cluster_bf16") ? (void)atomicAdd((half2*)there, half2{}) : (void)atomicAdd((__nv_bfloat162*)there, __nv_bfloat162{});
      __cluster_barrier_arrive(), __cluster_barrier_wait();
    });
    return 0;
  }
  static std::vector<Input> in(kInputs);
  for (uint32_t i = 0; i < kInputs; ++i) in[i] = input(i);
  static std::vector<Answer> own(kInputs), other(kInputs);
  emu::blocks_together(2, [] { emu::shared_region(smem, sizeof smem); });
  int functions = 0;
  const int unlike = each<0>([&](auto kernel, const char* name) {
    emu::run_grid(2 * kClusters, kLanes, dim3(2), 2 * kLanes * sizeof(Word), [&] { kernel(in.data(), own.data(), other.data()); });
    int n = 0;
    for (uint32_t i = 0; i < kInputs; ++i) n += memcmp(&own[i], &other[i], sizeof(Answer)) != 0;
    if (n) printf("%s: %d\n", name, n);
    ++functions;
    return n;
  });
  printf("%d functions, %u inputs each: %d answers in the other block's memory unlike those in the own one\n", functions, kInputs, unlike);
  return unlike != 0;
}
