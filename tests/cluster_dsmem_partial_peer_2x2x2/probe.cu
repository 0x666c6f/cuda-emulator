// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM partial peer-subset mapping after cluster synchronization.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_partial_peer_2x2x2_probe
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
constexpr uint32_t kRanks = kDimX * kDimY * kDimZ;  // portable 2x2x2 cluster (SIZE=8)
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255
constexpr uint32_t kWordsPerBlock = 72u;
constexpr uint32_t kInactiveSentinel = 0xFFFFFFFFu;

__device__ __host__ inline bool is_active(uint32_t rx, uint32_t ry, uint32_t rz) {
  return ((rx ^ ry ^ rz) & 1u) == 0u;
}

__device__ __host__ inline uint32_t active_store_peer(uint32_t rank) {
  switch (rank) {
    case 0u: return 3u;
    case 3u: return 5u;
    case 5u: return 6u;
    case 6u: return 0u;
    default: return kInactiveSentinel;
  }
}

__device__ __host__ inline uint32_t active_load_peer(uint32_t rank) {
  switch (rank) {
    case 3u: return 0u;
    case 5u: return 3u;
    case 6u: return 5u;
    case 0u: return 6u;
    default: return kInactiveSentinel;
  }
}

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xEF000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint32_t src_word(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return 0x5F000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0D00u * (i + 1u)) | (i & 0xFFu);
}

__device__ __host__ inline uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x7F000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

__device__ __host__ inline uint32_t first_byte_val(uint32_t case_id, uint32_t rank) {
  return (0x35u + 29u * case_id + 17u * rank) & 0xFFu;
}

__device__ __host__ inline uint32_t last_byte_val(uint32_t case_id, uint32_t rank) {
  return (0xC3u + 23u * case_id + 19u * rank) & 0xFFu;
}

__device__ __host__ inline uint32_t peer_last_tag(uint32_t sender_rank) {
  return (0xDDu + 13u * sender_rank) & 0xFFu;
}

__device__ __host__ inline uint32_t first_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_byte_val(case_id, rank);
}

__device__ __host__ inline uint32_t last_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, kSmemWords - 1u) & 0x00FFFFFFu) | (last_byte_val(case_id, rank) << 24);
}

__global__ void k_partial_subset_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const bool active = is_active(rel.x, rel.y, rel.z);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) smem[w] = first_guard_word(0u, rank);
      else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(0u, rank, w - kSrcOff);
      else if (w == kSmemWords - 1u) smem[w] = last_guard_word(0u, rank);
      else smem[w] = guard_word(0u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
    uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = active ? 1u : 0u;
    if (active) {
      const uint32_t peer = active_store_peer(rank);
      uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, peer));
      uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, peer));
      uint32_t* const peer_dst = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, peer));
      id[3] = peer;
      id[4] = __cluster_query_shared_rank(peer_last);
      id[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
               __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
      id[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
               __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
      id[7] = uint32_t(*peer_first);
      for (uint32_t i = 0u; i < kSlotWords; ++i) peer_dst[i] = store_word(rank, i);
      *peer_last = static_cast<uint8_t>(peer_last_tag(rank));
    } else {
      id[3] = kInactiveSentinel;
      id[4] = __cluster_query_shared_rank(self_last);
      id[5] = (__isCtaShared(self_first) && __isClusterShared(self_first) &&
               __isCtaShared(self_last) && __isClusterShared(self_last)) ? 1u : 0u;
      id[6] = 1u;
      id[7] = uint32_t(*self_first) | (uint32_t(*self_last) << 8);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kWordsPerBlock;
    for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_partial_subset_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const bool active = is_active(rel.x, rel.y, rel.z);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) smem[w] = first_guard_word(1u, rank);
      else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(1u, rank, w - kSrcOff);
      else if (w == kSmemWords - 1u) smem[w] = last_guard_word(1u, rank);
      else smem[w] = guard_word(1u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
    uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = active ? 1u : 0u;
    if (active) {
      const uint32_t peer = active_load_peer(rank);
      uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, peer));
      uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, peer));
      uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, peer));
      dst[3] = peer;
      dst[4] = __cluster_query_shared_rank(peer_last);
      dst[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
                __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
      dst[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
                __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
      dst[7] = uint32_t(*peer_first) | (uint32_t(*peer_last) << 8);
      for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer_src[i];
    } else {
      dst[3] = kInactiveSentinel;
      dst[4] = __cluster_query_shared_rank(self_last);
      dst[5] = (__isCtaShared(self_first) && __isClusterShared(self_first) &&
                __isCtaShared(self_last) && __isClusterShared(self_last)) ? 1u : 0u;
      dst[6] = 1u;
      dst[7] = uint32_t(*self_first) | (uint32_t(*self_last) << 8);
      for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = smem[kSrcOff + i];
    }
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

  run("partial_subset_store_2x2x2", k_partial_subset_store_2x2x2);
  run("partial_subset_load_2x2x2", k_partial_subset_load_2x2x2);

  cudaFree(d_out);
  return 0;
}
