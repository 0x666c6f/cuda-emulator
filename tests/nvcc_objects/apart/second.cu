// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <stdio.h>

#include "both.h"

__device__ int counter[2] = {100, 200};
__constant__ float scale = 0.5f;
extern __device__ int step;
static __device__ __noinline__ int own(int x) { return x - step; }
__device__ int twice(int x) { return 2 * own(x); }
__global__ void second(int* out) {
  const int i = threadIdx.x;
  out[i] = out[i] * 10 + own(i) + smaller(i, 7) + thrice(1) + counter[i & 1];
  if (i == 6) printf("second %d of %s\n", out[i], "both");
  __syncthreads();
  if (i == 3) {
    third<<<2, 8, 64>>>(1000, out, Work{1, 2.5});
    third<<<1, 1025>>>(5, out, Work{1, 2.5});
    const int error = cudaGetLastError();
    printf("launched, then %d %d\n", error, cudaGetLastError());
  }
}
void run_second(int* out) {
  const float other = 2;
  cudaMemcpyToSymbol(scale, &other, 4);
  second<<<1, 32>>>(out);
}
