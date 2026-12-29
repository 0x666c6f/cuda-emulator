// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a compile probe for portable depth-three 1x2x3 DSMEM boundary peer-rank reads and writes.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_1x2x3_z3peer_probe
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern __shared__ uint32_t smem[];

namespace {
constexpr uint32_t kRanks = 6u;  // portable 1x2x3 cluster (depth-three z=3)
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kWordsPerBlock = 72u;  // 8 identity + 64 words

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xF3000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x9D000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

__device__ __host__ inline uint32_t src_word(uint32_t owner_rank, uint32_t i) {
  return 0x4E000000u | ((owner_rank & 0xFu) << 16) | (0x0600u * (i + 1u)) | (i & 0xFFu);
}

__global__ void k_z3peer_store_1x2x3(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rel.y ^ 1u) + 2u * ((rel.z + 1u) % 3u);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = (w >= kSrcOff && w < kSrcOff + kSlotWords) ? src_word(rank, w - kSrcOff) : guard_word(0u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint32_t* const peer_base = static_cast<uint32_t*>(__cluster_map_shared_rank(smem, peer));
    uint8_t* const peer_last = static_cast<uint8_t*>(
        __cluster_map_shared_rank(reinterpret_cast<uint8_t*>(smem) + (kSmemBytes - 1u), peer));
    id[0] = rank;
    id[1] = rel.y;
    id[2] = rel.z;
    id[3] = peer;
    id[4] = __cluster_query_shared_rank(peer_last);
    id[5] = __isClusterShared(peer_last);
    id[6] = __isCtaShared(peer_last);
    id[7] = (__cluster_map_shared_rank(peer_last, rank) == (reinterpret_cast<uint8_t*>(smem) + (kSmemBytes - 1u))) ? 1u : 0u;
    for (uint32_t i = 0u; i < kSlotWords; ++i) peer_base[kStoreOff + i] = store_word(rank, i);
    *peer_last = static_cast<uint8_t>(0xA0u + rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kWordsPerBlock;
    for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_z3peer_load_1x2x3(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t load_peer = rel.y + 2u * ((rel.z + 2u) % 3u);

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
  attr.val.clusterDim = {1u, 2u, 3u};
  cudaLaunchConfig_t cfg = {dim3(1u, 2u, 3u), dim3(32u, 1u, 1u), kSmemBytes, nullptr, &attr, 1u};

  {
    cudaMemset(d_out, 0, n * sizeof(uint32_t));
    const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_z3peer_store_1x2x3, d_out);
    const cudaError_t e2 = cudaDeviceSynchronize();
    std::vector<uint32_t> host(n, 0u);
    if (e1 == cudaSuccess && e2 == cudaSuccess) cudaMemcpy(host.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    print_case("z3peer_store_1x2x3", e1, e2, host);
  }
  {
    cudaMemset(d_out, 0, n * sizeof(uint32_t));
    const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_z3peer_load_1x2x3, d_out);
    const cudaError_t e2 = cudaDeviceSynchronize();
    std::vector<uint32_t> host(n, 0u);
    if (e1 == cudaSuccess && e2 == cudaSuccess) cudaMemcpy(host.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    print_case("z3peer_load_1x2x3", e1, e2, host);
  }

  cudaFree(d_out);
  return 0;
}
