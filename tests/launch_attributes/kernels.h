// SPDX-License-Identifier: Apache-2.0
// Kernels that write down the clusters, the cooperative grid and the order in which they ran
#pragma once
#include <cooperative_groups.h>
#include <cuda_runtime.h>
namespace cg = cooperative_groups;

// The cluster of each block, and what the next block of the cluster has in its shared memory
__global__ void see(int* o) {
  __shared__ int room[4];
  if (threadIdx.x == 0) room[1] = blockIdx.x + 100;
  __cluster_barrier_arrive(), __cluster_barrier_wait();
  int got = room[1];
  const unsigned size = __clusterSizeInBlocks();
  if (size > 1) got = *static_cast<int*>(__cluster_map_shared_rank(&room[1], (__clusterRelativeBlockRank() + 1) % size));
  __cluster_barrier_arrive(), __cluster_barrier_wait();
  if (threadIdx.x == 0) o[blockIdx.x + gridDim.x * blockIdx.y] = __clusterDim().x * 1000000 + __clusterDim().y * 100000 + __clusterIdx().x * 10000 + got;
}
// All blocks at once: each reads what the next one wrote before the barrier
__global__ void meet(int* o) {
  const cg::grid_group g = cg::this_grid();
  const bool first = threadIdx.x == 0;
  if (first) o[blockIdx.x] = g.is_valid();
  if (!g.is_valid()) return;
  if (first) o[blockIdx.x + 100] = blockIdx.x * 3;
  g.sync();
  if (first) o[blockIdx.x] += 10 * o[(blockIdx.x + 1) % gridDim.x + 100];
  auto token = g.barrier_arrive();
  g.barrier_wait(cg::grid_group::arrival_token(token));
  if (first) o[blockIdx.x] += 1000 * o[(blockIdx.x + 2) % gridDim.x] / 10 % 10;
}
// The numbers of a thread in the grid
__global__ void numbers(long long* o) {
  const cg::grid_group g = cg::this_grid();
  const long long v[] = {(long long)g.size(), (long long)g.num_threads(), (long long)g.thread_rank(), g.group_dim().y, g.dim_threads().x, g.dim_threads().z, g.thread_index().x, g.thread_index().y, g.thread_index().z,
                         (long long)g.num_blocks(), (long long)g.block_rank(), g.block_index().z, g.dim_blocks().x};
  if (g.thread_rank() == 77)
    for (int i = 0; i < 13; i++) o[i] = v[i];
}
__global__ void only(int* o) { if (threadIdx.x == 0) o[blockIdx.x] = cg::this_grid().is_valid(); }
__global__ __cluster_dims__(2, 1, 1) void fixed(int* o) {
  if (threadIdx.x == 0) o[blockIdx.x] = __clusterDim().x * 1000 + __clusterRelativeBlockIdx().x * 10 + __clusterDimIsSpecified();
}
// The numbers of the kernels, as they come
__global__ void note(int* o, int id) { o[atomicAdd(o + 199, 1) + 180] = id; }
__global__ void early(int* o, int id) {
  o[atomicAdd(o + 199, 1) + 180] = id;
  cudaTriggerProgrammaticLaunchCompletion();
  o[atomicAdd(o + 199, 1) + 180] = id + 50;
}
__global__ void late(int* o, int id) { cudaGridDependencySynchronize(); o[atomicAdd(o + 199, 1) + 180] = id; }
