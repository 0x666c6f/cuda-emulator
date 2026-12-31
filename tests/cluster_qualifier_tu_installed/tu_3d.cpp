// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "tu_kernels.h"

namespace {
__shared__ uint32_t smem_tag;
}

__global__ __cluster_dims__(2, 2, 2) void k_tu_2x2x2(uint32_t* out) {
  if (threadIdx.x == 0u) {
    smem_tag = 0x3D000000u | __clusterRelativeBlockRank();
    const uint32_t b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const dim3 d = __clusterDim();
    const dim3 rel = __clusterRelativeBlockIdx();
    uint32_t* const o = out + b * kWordsPerBlock;
    o[0] = d.x;
    o[1] = d.y;
    o[2] = d.z;
    o[3] = __clusterDimIsSpecified() ? 1u : 0u;
    o[4] = __clusterSizeInBlocks();
    o[5] = rel.x | (rel.y << 8) | (rel.z << 16);
    o[6] = __clusterRelativeBlockRank();
    o[7] = __cluster_query_shared_rank(&smem_tag);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

TuKernel tu_kernel_2x2x2() { return k_tu_2x2x2; }
