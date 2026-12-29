// SPDX-License-Identifier: Apache-2.0
// The cluster kernels on a GB10: nvcc -std=c++17 -arch=sm_121a -O3 capture.cu -o capture && ./capture OUTPUT
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "kernels.h"

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  fprintf(stderr, "%s: %s\n", what, cudaGetErrorName(e));
  exit(1);
}
struct Gpu {
  std::vector<void*> made;
  uint32_t* buffer(size_t words) {
    void* p;
    ok(cudaMallocManaged(&p, 4 * words), "memory");
    memset(p, 0, 4 * words);
    made.push_back(p);
    return static_cast<uint32_t*>(p);
  }
  template <class... P, class... A>
  void launch(void (*kernel)(P...), Shape3 grid, uint32_t threads, size_t bytes, Shape3 cluster, A... args) {
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cluster.x, at[0].val.clusterDim.y = cluster.y, at[0].val.clusterDim.z = cluster.z;
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(grid.x, grid.y, grid.z);
    c.blockDim = threads;
    c.dynamicSmemBytes = bytes;
    c.attrs = at;
    c.numAttrs = cluster.x ? 1 : 0;
    ok(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "attribute");
    ok(cudaLaunchKernelEx(&c, kernel, args...), "launch");
    ok(cudaDeviceSynchronize(), "kernel");
  }
};
int main(int count, char** args) {
  if (count != 2) return 2;
  cudaDeviceProp p;
  ok(cudaGetDeviceProperties(&p, 0), "device");
  if (p.major != 12 || p.minor != 1) {
    fprintf(stderr, "not a GB10: %d.%d\n", p.major, p.minor);
    return 1;
  }
  Gpu gpu;
  const auto results = all_cases(gpu);
  return !write(args[1], results);
}
