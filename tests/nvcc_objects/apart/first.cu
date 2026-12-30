// SPDX-License-Identifier: Apache-2.0
// Two sources that use each other's device code, for nvcc -rdc=true. first.ptx and second.ptx are what nvcc 13.5 makes of them with -rdc=true -gencode arch=compute_121a,code=compute_121a -no-compress
#include <cuda_runtime.h>
#include <stdio.h>

#include "both.h"

extern __device__ int counter[2];
extern __constant__ float scale;
__device__ int step = 3;
static __device__ __noinline__ int own(int x) { return x + step; }
__device__ int (*const choices[2])(int) = {twice, thrice};
__device__ int thrice(int x) { return 3 * own(x); }
__global__ void first(int* out) {
  const int i = threadIdx.x;
  out[i] = choices[i & 1](own(i)) + smaller(i, 20) + int(scale * i);
  if (i == 5) printf("first %d of %s\n", out[i], "two");
  atomicAdd(&counter[i & 1], i);
}
// Launched by second
__global__ void third(int more, int* out, Work work) {
  extern __shared__ int room[];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  room[threadIdx.x] = int(work.value * i) + work.kind;
  __syncthreads();
  out[i] += room[blockDim.x - 1 - threadIdx.x] + more;
}
#define RUN(kernel, ...) kernel<<<__VA_ARGS__>>>
#include "host.h"
