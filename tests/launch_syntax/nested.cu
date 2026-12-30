// SPDX-License-Identifier: Apache-2.0
// Kernels that launch kernels, as they are written for CUDA's dynamic parallelism. nvcc needs -rdc=true for them
#include <cuda_runtime.h>

#include <cstdio>

__global__ void leaf(int* out, int from, int n, int depth) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) atomicAdd(out + from + i, depth * 100 + (from + i) % 7); }
template <int Parts> __global__ void split(int* out, int from, int n, int depth) {  // each block takes a part, and either fills it or splits it again
  const int part = n / Parts, at = from + part * blockIdx.x, size = blockIdx.x == Parts - 1 ? n - part * (Parts - 1) : part;
  if (threadIdx.x) return;
  if (size <= 40 || depth == 3) leaf<<<(size + 31) / 32, 32>>>(out, at, size, depth);
  else split<Parts><<<Parts, 4>>>(out, at, size, depth + 1);
}
int main() {
  constexpr int kAll = 3000; int *p, v[kAll]; cudaMalloc(&p, sizeof v); cudaMemset(p, 0, sizeof v);
  split<3><<<3, 4>>>(p, 0, kAll, 1); split<2><<<2, 32>>>(p, 500, 900, 2);
  cudaDeviceSynchronize(); cudaMemcpy(v, p, sizeof v, cudaMemcpyDeviceToHost); unsigned h = 2166136261u; for (int x : v) h = (h ^ unsigned(x)) * 16777619u;
  printf("nested %08x, error %d\n", h, int(cudaGetLastError()));
}
