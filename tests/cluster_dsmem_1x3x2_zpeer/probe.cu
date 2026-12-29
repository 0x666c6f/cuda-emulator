// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable depth-two 1x3x2 non-multicast DSMEM peer-rank loads and stores.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_1x3x2_zpeer_probe
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern __shared__ uint32_t smem[];

namespace {
constexpr uint32_t kRanks = 6u;  // portable 1x3x2 cluster (depth-two, non-power-of-two y=3)
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kWordsPerBlock = 72u;  // 8 identity + 64 words

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xD1000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x7E000000u | ((sender_rank & 0xFu) << 16) | (0x0900u * (i + 1u)) | (i & 0xFFu);
}

__device__ __host__ inline uint32_t src_word(uint32_t owner_rank, uint32_t i) {
  return 0x5B000000u | ((owner_rank & 0xFu) << 16) | (0x0700u * (i + 1u)) | (i & 0xFFu);
}

__global__ void k_zpeer_store_1x3x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t z_peer = rel.y + 3u * (rel.z ^ 1u);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = (w >= kSrcOff && w < kSrcOff + kSlotWords) ? src_word(rank, w - kSrcOff) : guard_word(0u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint32_t* const peer_dst = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, z_peer));
    id[0] = rank;
    id[1] = rel.y;
    id[2] = rel.z;
    id[3] = z_peer;
    id[4] = __cluster_query_shared_rank(peer_dst);
    id[5] = __isClusterShared(peer_dst);
    id[6] = __isCtaShared(peer_dst);
    id[7] = (__cluster_map_shared_rank(peer_dst, rank) == (smem + kStoreOff)) ? 1u : 0u;
    for (uint32_t i = 0u; i < kSlotWords; ++i) peer_dst[i] = store_word(rank, i);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kWordsPerBlock;
    for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_zpeer_load_1x3x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t load_peer = ((rel.y + 1u) % 3u) + 3u * (rel.z ^ 1u);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = (w >= kSrcOff && w < kSrcOff + kSlotWords) ? src_word(rank, w - kSrcOff) : guard_word(1u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, load_peer));
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.y;
    dst[2] = rel.z;
    dst[3] = load_peer;
    dst[4] = __cluster_query_shared_rank(peer_src);
    dst[5] = __isClusterShared(peer_src);
    dst[6] = __isCtaShared(peer_src);
    dst[7] = (__cluster_map_shared_rank(peer_src, rank) == (smem + kSrcOff)) ? 1u : 0u;
    for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer_src[i];
    uint32_t pos = 16u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kSrcOff && w < kSrcOff + kSlotWords) continue;
      dst[pos++] = smem[w];
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

void print_case(const char* name, cudaError_t e1, cudaError_t e2, const std::vector<uint32_t>& words) {
  if (e1 != cudaSuccess || e2 != cudaSuccess) {
    std::fprintf(stderr, "case %s failed: launch=%d sync=%d\n", name, int(e1), int(e2));
    std::exit(1);
  }
  std::printf("case %s count=%zu", name, words.size());
  for (uint32_t w : words) std::printf(" %08x", w);
  std::printf("\n");
}
}  // namespace

int main() {
  const size_t n = kRanks * kWordsPerBlock;
  uint32_t* d_out = nullptr;
  if (cudaMalloc(&d_out, n * sizeof(uint32_t)) != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }

  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {1u, 3u, 2u};
  cudaLaunchConfig_t cfg = {dim3(1u, 3u, 2u), dim3(32u, 1u, 1u), kSmemBytes, nullptr, &attr, 1u};

  {
    cudaMemset(d_out, 0, n * sizeof(uint32_t));
    const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_zpeer_store_1x3x2, d_out);
    const cudaError_t e2 = cudaDeviceSynchronize();
    std::vector<uint32_t> host(n, 0u);
    if (e1 == cudaSuccess && e2 == cudaSuccess) cudaMemcpy(host.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    print_case("zpeer_store_1x3x2", e1, e2, host);
  }
  {
    cudaMemset(d_out, 0, n * sizeof(uint32_t));
    const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_zpeer_load_1x3x2, d_out);
    const cudaError_t e2 = cudaDeviceSynchronize();
    std::vector<uint32_t> host(n, 0u);
    if (e1 == cudaSuccess && e2 == cudaSuccess) cudaMemcpy(host.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    print_case("zpeer_load_1x3x2", e1, e2, host);
  }

  cudaFree(d_out);
  return 0;
}
