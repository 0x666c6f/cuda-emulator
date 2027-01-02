// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM aligned 32-bit (uint32_t) peer stores and loads
// at the last aligned 32-bit word (smem[63], bytes 252..255) and first 32-bit word (smem[0]) with intact guards.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_packed32_2x2x2_probe
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern __shared__ uint32_t smem[];

namespace {
constexpr uint32_t kDimX = 2u;
constexpr uint32_t kDimY = 2u;
constexpr uint32_t kDimZ = 2u;
constexpr uint32_t kRanks = kDimX * kDimY * kDimZ;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kFirstWordIdx = 0u;
constexpr uint32_t kAdjWordIdx = 62u;
constexpr uint32_t kLastWordIdx = 63u;
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE3000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint32_t first_w32(uint32_t case_id, uint32_t rank) {
  return 0x33000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | ((rank * 37u + 17u) & 0xFFFFu);
}

__device__ __host__ inline uint32_t init_last_w32(uint32_t case_id, uint32_t rank) {
  return 0x43000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | ((rank * 53u + 29u) & 0xFFFFu);
}

__device__ __host__ inline uint32_t peer_last_w32(uint32_t sender_rank) {
  return 0x6C000000u | ((sender_rank & 0xFu) << 16) | ((sender_rank * 71u + 0x1235u) & 0xFFFFu);
}

__device__ __host__ inline uint32_t src_w32(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return 0x53000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0D00u * (i + 1u)) | i;
}

__device__ __host__ inline uint32_t store_w32(uint32_t sender_rank, uint32_t i) {
  return 0x73000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | i;
}

__global__ void k_packed32_boundary_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 1u) & 7u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == kFirstWordIdx) smem[w] = first_w32(0u, rank);
      else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_w32(0u, rank, w - kSrcOff);
      else if (w == kLastWordIdx) smem[w] = init_last_w32(0u, rank);
      else smem[w] = guard_word(0u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint32_t* const self_w0 = smem + kFirstWordIdx;
    uint32_t* const self_w62 = smem + kAdjWordIdx;
    uint32_t* const self_w63 = smem + kLastWordIdx;
    uint32_t* const peer_w0 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w0, peer));
    uint32_t* const peer_w62 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w62, peer));
    uint32_t* const peer_w63 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w63, peer));
    uint32_t* const peer_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, peer));
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = peer;
    id[3] = __cluster_query_shared_rank(peer_w63);
    id[4] = (__isClusterShared(peer_w0) && !__isCtaShared(peer_w0) &&
             __isClusterShared(peer_w63) && !__isCtaShared(peer_w63)) ? 1u : 0u;
    id[5] = (__cluster_map_shared_rank(peer_w0, rank) == self_w0 &&
             __cluster_map_shared_rank(peer_w63, rank) == self_w63) ? 1u : 0u;
    id[6] = *peer_w0;
    id[7] = *peer_w62;
    for (uint32_t i = 0u; i < kSlotWords; ++i) peer_slot[i] = store_w32(rank, i);
    *peer_w63 = peer_last_w32(rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kWordsPerBlock;
    for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_packed32_boundary_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 7u) & 7u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == kFirstWordIdx) smem[w] = first_w32(1u, rank);
      else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_w32(1u, rank, w - kSrcOff);
      else if (w == kLastWordIdx) smem[w] = init_last_w32(1u, rank);
      else smem[w] = guard_word(1u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const self_w0 = smem + kFirstWordIdx;
    uint32_t* const self_w63 = smem + kLastWordIdx;
    uint32_t* const peer_w0 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w0, peer));
    uint32_t* const peer_w63 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w63, peer));
    uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, peer));
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = peer;
    dst[3] = __cluster_query_shared_rank(peer_w63);
    dst[4] = (__isClusterShared(peer_w0) && !__isCtaShared(peer_w0) &&
              __isClusterShared(peer_w63) && !__isCtaShared(peer_w63)) ? 1u : 0u;
    dst[5] = (__cluster_map_shared_rank(peer_w0, rank) == self_w0 &&
              __cluster_map_shared_rank(peer_w63, rank) == self_w63) ? 1u : 0u;
    dst[6] = *peer_w0;
    dst[7] = *peer_w63;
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
  std::vector<uint32_t> h_out(n, 0u);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {kDimX, kDimY, kDimZ};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(kDimX, kDimY, kDimZ);
  cfg.blockDim = dim3(32u, 1u, 1u);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  auto run = [&](const char* name, void (*fn)(uint32_t*)) {
    if (cudaMemset(d_out, 0, n * sizeof(uint32_t)) != cudaSuccess) std::exit(1);
    cudaError_t e1 = cudaLaunchKernelEx(&cfg, fn, d_out);
    cudaError_t e2 = (e1 == cudaSuccess) ? cudaDeviceSynchronize() : cudaSuccess;
    if (e1 == cudaSuccess && e2 == cudaSuccess) {
      if (cudaMemcpy(h_out.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) std::exit(1);
    }
    print_case(name, e1, e2, h_out);
  };

  run("packed32_boundary_store_2x2x2", k_packed32_boundary_store_2x2x2);
  run("packed32_boundary_load_2x2x2", k_packed32_boundary_load_2x2x2);

  cudaFree(d_out);
  return 0;
}
