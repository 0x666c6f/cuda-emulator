// SPDX-License-Identifier: Apache-2.0
// Bounded CUDA 13.5 probe for __threadfence_cluster (max 8 blocks/launch).
// Compile on GB10: /usr/local/cuda-13.5/bin/nvcc -O2 -arch=sm_121a probe.cu -o cluster_fence_probe
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr uint32_t kSmemWords = 256u;
constexpr uint32_t kPayloadWords = 16u;
constexpr uint32_t kRounds = 2u;
constexpr uint32_t kChainWords = 4u;
constexpr uint32_t kSplitWords = 8u;

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ uint32_t* at_rank(uint32_t* p, uint32_t r) {
  return static_cast<uint32_t*>(__cluster_map_shared_rank(p, r));
}

__device__ __forceinline__ uint32_t flat_block() {
  return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
}

__global__ void k_fence_handoff(uint32_t* out) {
  __shared__ uint32_t smem[kSmemWords];
  if (threadIdx.x == 0) {
    smem[0] = 0u;
    smem[1] = 0u;
    for (uint32_t i = 4u; i < 36u; ++i) smem[i] = 0u;
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    const uint32_t n = __clusterSizeInBlocks();
    const uint32_t rank = __clusterRelativeBlockRank();
    const uint32_t next = (rank + 1u) % n;
    const uint32_t prev = (rank + n - 1u) % n;
    const uint32_t b = flat_block();
    for (uint32_t round = 0u; round < kRounds; ++round) {
      if (round > 0u) {
        while (*(volatile uint32_t*)(smem + 1) < round) __threadfence_cluster();
        __threadfence_cluster();
      }
      uint32_t* const peer_buf = at_rank(smem + 4u + round * kPayloadWords, next);
      for (uint32_t w = 0u; w < kPayloadWords; ++w) {
        peer_buf[w] = mix32(0x13579bdfu ^ (b << 12) ^ (rank << 8) ^ (round << 5) ^ w);
      }
      __threadfence_cluster();
      atomicAdd(at_rank(smem, next), 1u);

      while (*(volatile uint32_t*)smem < round + 1u) __threadfence_cluster();
      __threadfence_cluster();
      uint32_t acc = 0x2468ace0u ^ (round << 16) ^ rank;
      for (uint32_t w = 0u; w < kPayloadWords; ++w) {
        const uint32_t v = smem[4u + round * kPayloadWords + w];
        acc = mix32(acc ^ v ^ (w * 0x9e3779b9u));
      }
      out[b * kRounds + round] = acc;
      __threadfence_cluster();
      atomicAdd(at_rank(smem + 1, prev), 1u);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

__global__ void k_fence_chain(uint32_t* out) {
  __shared__ uint32_t smem[kSmemWords];
  if (threadIdx.x == 0) {
    smem[0] = 0u;
    for (uint32_t w = 0u; w < kChainWords; ++w) smem[4u + w] = 0u;
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    const uint32_t n = __clusterSizeInBlocks();
    const uint32_t rank = __clusterRelativeBlockRank();
    const uint32_t next = (rank + 1u) % n;
    const uint32_t b = flat_block();
    uint32_t state[kChainWords];
    if (rank == 0u) {
      for (uint32_t w = 0u; w < kChainWords; ++w) state[w] = mix32(0xa5a50000u ^ (b << 4) ^ w);
      uint32_t* const peer = at_rank(smem + 4u, next);
      for (uint32_t w = 0u; w < kChainWords; ++w) peer[w] = state[w];
      __threadfence_cluster();
      atomicAdd(at_rank(smem, next), 1u);

      while (*(volatile uint32_t*)smem == 0u) __threadfence_cluster();
      __threadfence_cluster();
      for (uint32_t w = 0u; w < kChainWords; ++w) out[b * kChainWords + w] = smem[4u + w];
    } else {
      while (*(volatile uint32_t*)smem == 0u) __threadfence_cluster();
      __threadfence_cluster();
      for (uint32_t w = 0u; w < kChainWords; ++w) {
        const uint32_t incoming = smem[4u + w];
        state[w] = mix32(incoming ^ (b << 8) ^ (rank << 4) ^ w);
        out[b * kChainWords + w] = state[w];
      }
      uint32_t* const peer = at_rank(smem + 4u, next);
      for (uint32_t w = 0u; w < kChainWords; ++w) peer[w] = state[w];
      __threadfence_cluster();
      atomicAdd(at_rank(smem, next), 1u);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

__global__ void k_fence_relaxed_split(uint32_t* out) {
  __shared__ uint32_t smem[kSmemWords];
  const uint32_t b = flat_block();
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t n = __clusterSizeInBlocks();
  if (threadIdx.x < kSplitWords) {
    smem[64u + threadIdx.x] = mix32(0x55aa1234u ^ (b << 6) ^ (rank << 3) ^ threadIdx.x);
  }
  __syncthreads();
  __threadfence_cluster();
  __cluster_barrier_arrive_relaxed();
  uint32_t local = mix32((b << 8) ^ threadIdx.x);
  for (int i = 0; i < 8; ++i) local = mix32(local + uint32_t(i));
  __cluster_barrier_wait();
  __threadfence_cluster();
  if (threadIdx.x < kSplitWords) {
    const uint32_t peer = (rank + n - 1u) % n;
    const uint32_t got = at_rank(smem + 64u, peer)[threadIdx.x];
    out[b * kSplitWords + threadIdx.x] = local ^ got;
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

struct Layout {
  const char* label;
  dim3 grid;
  dim3 cluster;
};

template <typename Kernel>
void run_one(const char* name, const Layout& l, uint32_t words_per_block, Kernel kernel, uint32_t* d_out) {
  const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
  const size_t n = size_t(blocks) * words_per_block;
  cudaMemset(d_out, 0, n * sizeof(uint32_t));
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {l.cluster.x, l.cluster.y, l.cluster.z};
  cudaLaunchConfig_t cfg = {l.grid, dim3(32, 1, 1), 0, nullptr, &attr, 1};
  const cudaError_t e1 = cudaLaunchKernelEx(&cfg, kernel, d_out);
  const cudaError_t e2 = cudaDeviceSynchronize();
  std::vector<uint32_t> host(n, 0u);
  if (e1 == cudaSuccess && e2 == cudaSuccess) cudaMemcpy(host.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
  std::printf("%s %s launch=%d sync=%d words=", name, l.label, int(e1), int(e2));
  for (size_t i = 0; i < n; ++i) std::printf("%s%08x", i ? "," : "", host[i]);
  std::printf("\n");
}
}  // namespace

int main() {
  const Layout layouts[] = {
      {"2x1x1_g4x1x1", dim3(4, 1, 1), dim3(2, 1, 1)},
      {"4x1x1_g8x1x1", dim3(8, 1, 1), dim3(4, 1, 1)},
      {"2x2x1_g4x2x1", dim3(4, 2, 1), dim3(2, 2, 1)},
      {"2x2x2_g2x2x2", dim3(2, 2, 2), dim3(2, 2, 2)},
  };
  uint32_t* d_out = nullptr;
  if (cudaMalloc(&d_out, 8 * kSplitWords * sizeof(uint32_t)) != cudaSuccess) return 2;
  for (const Layout& l : layouts) {
    run_one("handoff", l, kRounds, k_fence_handoff, d_out);
    run_one("chain", l, kChainWords, k_fence_chain, d_out);
    run_one("split", l, kSplitWords, k_fence_relaxed_split, d_out);
  }
  cudaFree(d_out);
  return 0;
}
