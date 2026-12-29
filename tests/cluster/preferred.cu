// SPDX-License-Identifier: Apache-2.0
// The launches of preferred.h on a GB10: nvcc -std=c++17 -arch=sm_121a -O3 preferred.cu -o preferred && ./preferred OUTPUT
// Each result begins with what the launch returned, the last error and what the synchronization returned.
// Do not add a preferred cluster of more than 32 blocks: with driver 580 the launch can succeed with blocks that leave no result, or end the context (README.md).
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>

#include "preferred.h"

int main(int count, char** args) {
  cudaDeviceProp p;
  if (count != 2 || cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 12 || p.minor != 1) return 2;
  uint32_t* out;
  if (cudaMallocManaged(&out, 4 * kGeometryWords * 1024) != cudaSuccess) return 2;
  std::vector<Result> results;
  for (const Preferred& launch : preferred_launches()) {
    const size_t words = kGeometryWords * launch.blocks();
    memset(out, 0, 4 * words);
    cudaLaunchAttribute at[2] = {};
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(launch.grid.x, launch.grid.y, launch.grid.z);
    c.blockDim = launch.threads;
    c.dynamicSmemBytes = 64;
    c.attrs = at;
    c.numAttrs = attributes(launch, at);
    if (cudaFuncSetAttribute(k_geometry, cudaFuncAttributeNonPortableClusterSizeAllowed, launch.allowed) != cudaSuccess) return 2;
    const uint32_t status = cudaLaunchKernelEx(&c, k_geometry, out, launch.cycles), last = cudaGetLastError(), end = cudaDeviceSynchronize();
    Result r = {launch.name(), {status, last, end}};
    if (!status) r.words.insert(r.words.end(), out, out + words);
    results.push_back(r);
  }
  return !write(args[1], results);
}
