// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "tu_kernels.h"

__global__ void __cluster_dims__(2, 2, 1) k_tu_2x2x1(unsigned* out) {
  if (threadIdx.x == 0) {
    const unsigned b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const dim3 d = __clusterDim();
    out[b] = (d.x << 20) | (d.y << 12) | (d.z << 4) | (__clusterDimIsSpecified() ? 1u : 0u);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

ClusterKernel tu_kernel_2x2x1() { return k_tu_2x2x1; }
