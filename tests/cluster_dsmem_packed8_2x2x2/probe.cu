// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM byte-width (uint8_t) peer stores and loads
// at the last in-range byte (offset 255) and offset 0 with intact adjacent-byte guards.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_packed8_2x2x2_probe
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
constexpr uint32_t kSlotBytes = 8u;
constexpr uint32_t kStoreWordOff = 8u;
constexpr uint32_t kSrcWordOff = 16u;
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kAdjByteOff = kSmemBytes - 2u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE5000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint32_t pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
         (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
}

__device__ __host__ inline uint8_t first_b8(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>((0x21u + 29u * case_id + 17u * rank) & 0xFFu);
}

__device__ __host__ inline uint8_t adj_guard_b8(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>((0x93u + 11u * case_id + 13u * rank) & 0xFFu);
}

__device__ __host__ inline uint8_t init_last_b8(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>((0xC1u + 23u * case_id + 19u * rank) & 0xFFu);
}

__device__ __host__ inline uint8_t peer_last_b8(uint32_t sender_rank) {
  return static_cast<uint8_t>((0xE7u + 13u * sender_rank) & 0xFFu);
}

__device__ __host__ inline uint8_t src_b8(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint8_t>((0x40u + 31u * case_id + 19u * owner_rank + 7u * i) & 0xFFu);
}

__device__ __host__ inline uint8_t store_b8(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint8_t>((0x70u + 23u * sender_rank + 11u * i) & 0xFFu);
}

__device__ __host__ inline uint32_t word0_val(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_b8(case_id, rank);
}

__device__ __host__ inline uint32_t word63_val(uint32_t case_id, uint32_t rank, uint8_t b255) {
  return pack4(static_cast<uint8_t>(0x3Fu), static_cast<uint8_t>((rank & 0xFu) | 0xA0u),
               adj_guard_b8(case_id, rank), b255);
}

__global__ void k_packed8_boundary_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 1u) & 7u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) {
        smem[w] = word0_val(0u, rank);
      } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) {
        const uint32_t idx = (w - kSrcWordOff) * 4u;
        smem[w] = pack4(src_b8(0u, rank, idx), src_b8(0u, rank, idx + 1u),
                        src_b8(0u, rank, idx + 2u), src_b8(0u, rank, idx + 3u));
      } else if (w == kSmemWords - 1u) {
        smem[w] = word63_val(0u, rank, init_last_b8(0u, rank));
      } else {
        smem[w] = guard_word(0u, rank, w);
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);
    uint8_t* const self_b0 = smem8 + kFirstByteOff;
    uint8_t* const self_b254 = smem8 + kAdjByteOff;
    uint8_t* const self_b255 = smem8 + kLastByteOff;
    uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
    uint8_t* const peer_b254 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b254, peer));
    uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
    uint8_t* const peer_slot8 = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kStoreWordOff * 4u, peer));
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = peer;
    id[3] = __cluster_query_shared_rank(peer_b255);
    id[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
             __isClusterShared(peer_b255) && !__isCtaShared(peer_b255)) ? 1u : 0u;
    id[5] = (__cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
             __cluster_map_shared_rank(peer_b255, rank) == self_b255) ? 1u : 0u;
    id[6] = kLastByteOff;
    id[7] = static_cast<uint32_t>(*peer_b0) | (static_cast<uint32_t>(*peer_b254) << 8);
    for (uint32_t i = 0u; i < kSlotBytes; ++i) peer_slot8[i] = store_b8(rank, i);
    *peer_b255 = peer_last_b8(rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kWordsPerBlock;
    for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_packed8_boundary_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 7u) & 7u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) {
        smem[w] = word0_val(1u, rank);
      } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) {
        const uint32_t idx = (w - kSrcWordOff) * 4u;
        smem[w] = pack4(src_b8(1u, rank, idx), src_b8(1u, rank, idx + 1u),
                        src_b8(1u, rank, idx + 2u), src_b8(1u, rank, idx + 3u));
      } else if (w == kSmemWords - 1u) {
        smem[w] = word63_val(1u, rank, init_last_b8(1u, rank));
      } else {
        smem[w] = guard_word(1u, rank, w);
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);
    uint8_t* const self_b0 = smem8 + kFirstByteOff;
    uint8_t* const self_b254 = smem8 + kAdjByteOff;
    uint8_t* const self_b255 = smem8 + kLastByteOff;
    uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
    uint8_t* const peer_b254 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b254, peer));
    uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
    uint8_t* const peer_src8 = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kSrcWordOff * 4u, peer));
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = peer;
    dst[3] = __cluster_query_shared_rank(peer_b255);
    dst[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
              __isClusterShared(peer_b255) && !__isCtaShared(peer_b255)) ? 1u : 0u;
    dst[5] = (__cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
              __cluster_map_shared_rank(peer_b255, rank) == self_b255) ? 1u : 0u;
    dst[6] = kLastByteOff;
    dst[7] = static_cast<uint32_t>(*peer_b0) | (static_cast<uint32_t>(*peer_b254) << 8) |
             (static_cast<uint32_t>(*peer_b255) << 16);
    for (uint32_t i = 0u; i < kSlotBytes / 4u; ++i) {
      dst[8u + i] = pack4(peer_src8[4u * i], peer_src8[4u * i + 1u],
                          peer_src8[4u * i + 2u], peer_src8[4u * i + 3u]);
    }
    uint32_t pos = 10u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) continue;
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

  run("packed8_boundary_store_2x2x2", k_packed8_boundary_store_2x2x2);
  run("packed8_boundary_load_2x2x2", k_packed8_boundary_load_2x2x2);

  cudaFree(d_out);
  return 0;
}
