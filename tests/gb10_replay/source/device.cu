// nvcc -arch=sm_121 -std=c++17 -O3 -Iout device.cu -o device && ./device > gpu.bin
#include "kernel.cu"

#include "words.h"

int main() {
  unsigned long long *in, *out, *cells;
  const size_t bytes = sizeof *out * 2 * kCases * kThreads;
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  fprintf(stderr, "%s\n", p.name);
  if (cudaMallocManaged(&in, 32 * kThreads) || cudaMallocManaged(&out, bytes) || cudaMallocManaged(&cells, 8 * kThreads)) return 1;
  memset(out, 0xEE, bytes);
  inputs(in);
#define RUN(k)                                 \
  part##k<<<kBlocks, kBlock>>>(in, out, cells); \
  if (cudaError_t e = cudaDeviceSynchronize()) return fprintf(stderr, "part " #k ": %s\n", cudaGetErrorString(e)), 1;
  RUN(0) RUN(1) RUN(2) RUN(3) RUN(4) RUN(5) RUN(6) RUN(7)
  cudaLaunchAttribute at[1] = {};
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 2;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(2, 2, 2), c.blockDim = dim3(kBlock), c.attrs = at, c.numAttrs = 1;
  const unsigned long long* input = in;
  if (cudaError_t e = cudaLaunchKernelEx(&c, clusters, input, out, 0, (int)kThreads)) return fprintf(stderr, "clusters: %s\n", cudaGetErrorString(e)), 1;
  clusters<<<8, kBlock>>>(in, out, kHalf, kThreads);
  if (cudaError_t e = cudaDeviceSynchronize()) return fprintf(stderr, "clusters: %s\n", cudaGetErrorString(e)), 1;
  return answers(in, out) ? 0 : 1;
}
