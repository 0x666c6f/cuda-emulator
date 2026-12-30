// SPDX-License-Identifier: Apache-2.0
// Kernels and variables of a program whose device code nvcc makes. kernels.ptx is that of nvcc 13.5 with -gencode arch=compute_121a,code=compute_121a -no-compress and no other option
#include <cooperative_groups.h>
#include <cuda_runtime.h>

struct Pair {
  char kind;
  double value;
};
__device__ int seen[4] = {10, 20, 30, 40};
__device__ float only_here[3] = {0.25f, 0.5f, 0.75f};
__constant__ float weights[2] = {0.5f, 2.f};
__managed__ int total = 9;

static __device__ int number() { return blockIdx.x * blockDim.x + threadIdx.x; }
template <class T>
__global__ void mix(T* out, int n, float a) {
  const int i = number();
  if (i < n) out[i] = T(a * i * weights[1] + seen[i & 3] + total + only_here[i % 3]);
}
static __global__ void tell(int* out, Pair p) {
  out[number()] = int(p.value) + p.kind;
  if (number() == 0) total += 5, seen[1]++, only_here[0] += 1;
}
__global__ void rooms(int* out) {
  __shared__ int room[1024];
  extern __shared__ int more[];
  room[threadIdx.x] = threadIdx.x, more[threadIdx.x] = 3;
  __syncthreads();
  out[number()] = room[(threadIdx.x + 1) % blockDim.x] * more[(threadIdx.x + 9) % blockDim.x];
}
__global__ void large(int* out) {
  __shared__ int room[10000];
  room[threadIdx.x * 300] = 1;
  out[number()] = room[threadIdx.x * 300];
}
__global__ void meet(int* place, int* out) {
  const cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  if (threadIdx.x == 0) place[blockIdx.x] = 7 * blockIdx.x;
  grid.sync();
  if (threadIdx.x == 0) out[blockIdx.x] = place[(blockIdx.x + 1) % gridDim.x];
}
__global__ void ranks(int* out) {
  if (threadIdx.x == 0) out[blockIdx.x] = 100 * __clusterRelativeBlockRank() + __clusterSizeInBlocks();
}

#define RUN(kernel, ...) kernel<<<__VA_ARGS__>>>
#include "host.h"
