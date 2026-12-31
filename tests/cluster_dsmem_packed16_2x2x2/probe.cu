// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM aligned 16-bit (uint16_t) near-boundary
// peer loads and stores at byte offsets 2..3 and 252..253 with intact adjacent-byte guards.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_packed16_2x2x2_probe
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
constexpr uint32_t kSlotHalfs = 8u;
constexpr uint32_t kStoreWordOff = 8u;
constexpr uint32_t kSrcWordOff = 16u;
constexpr uint32_t kLoHalfIdx = 1u;
constexpr uint32_t kHiHalfIdx = 126u;
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE4000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint16_t lo_guard_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0xA100u | ((case_id & 0xFu) << 4) | (rank & 0xFu));
}

__device__ __host__ inline uint16_t lo_val_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0x3100u | ((case_id & 0xFu) << 4) | ((rank * 13u + 5u) & 0xFFu));
}

__device__ __host__ inline uint16_t hi_val_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0x4200u | ((case_id & 0xFu) << 4) | ((rank * 19u + 7u) & 0xFFu));
}

__device__ __host__ inline uint16_t hi_guard_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0xB900u | ((case_id & 0xFu) << 4) | (rank & 0xFu));
}

__device__ __host__ inline uint16_t peer_hi_tag_h16(uint32_t sender_rank) {
  return static_cast<uint16_t>(0x6D00u | ((sender_rank * 23u + 11u) & 0xFFu));
}

__device__ __host__ inline uint16_t src_h16(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint16_t>(0x5000u | ((case_id & 0x1u) << 11) | ((owner_rank & 0x7u) << 8) | ((i * 29u + 3u) & 0xFFu));
}

__device__ __host__ inline uint16_t store_h16(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint16_t>(0x7000u | ((sender_rank & 0x7u) << 8) | ((i * 31u + 9u) & 0xFFu));
}

__device__ __host__ inline uint32_t pack16(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ void k_packed16_boundary_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 1u) & 7u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) {
        smem[w] = pack16(lo_guard_h16(0u, rank), lo_val_h16(0u, rank));
      } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) {
        const uint32_t idx = (w - kSrcWordOff) * 2u;
        smem[w] = pack16(src_h16(0u, rank, idx), src_h16(0u, rank, idx + 1u));
      } else if (w == kSmemWords - 1u) {
        smem[w] = pack16(hi_val_h16(0u, rank), hi_guard_h16(0u, rank));
      } else {
        smem[w] = guard_word(0u, rank, w);
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);
    uint16_t* const self_lo16 = smem16 + kLoHalfIdx;
    uint16_t* const self_hi16 = smem16 + kHiHalfIdx;
    uint16_t* const peer_lo16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_lo16, peer));
    uint16_t* const peer_hi16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_hi16, peer));
    uint16_t* const peer_slot16 = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kStoreWordOff * 2u, peer));
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = peer;
    id[3] = __cluster_query_shared_rank(peer_hi16);
    id[4] = (__isClusterShared(peer_lo16) && !__isCtaShared(peer_lo16) &&
             __isClusterShared(peer_hi16) && !__isCtaShared(peer_hi16)) ? 1u : 0u;
    id[5] = (__cluster_map_shared_rank(peer_lo16, rank) == self_lo16 &&
             __cluster_map_shared_rank(peer_hi16, rank) == self_hi16) ? 1u : 0u;
    id[6] = kHiHalfIdx * 2u;
    id[7] = static_cast<uint32_t>(*peer_lo16);
    for (uint32_t i = 0u; i < kSlotHalfs; ++i) peer_slot16[i] = store_h16(rank, i);
    *peer_hi16 = peer_hi_tag_h16(rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kWordsPerBlock;
    for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_packed16_boundary_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 7u) & 7u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) {
        smem[w] = pack16(lo_guard_h16(1u, rank), lo_val_h16(1u, rank));
      } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) {
        const uint32_t idx = (w - kSrcWordOff) * 2u;
        smem[w] = pack16(src_h16(1u, rank, idx), src_h16(1u, rank, idx + 1u));
      } else if (w == kSmemWords - 1u) {
        smem[w] = pack16(hi_val_h16(1u, rank), hi_guard_h16(1u, rank));
      } else {
        smem[w] = guard_word(1u, rank, w);
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);
    uint16_t* const self_lo16 = smem16 + kLoHalfIdx;
    uint16_t* const self_hi16 = smem16 + kHiHalfIdx;
    uint16_t* const peer_lo16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_lo16, peer));
    uint16_t* const peer_hi16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_hi16, peer));
    uint16_t* const peer_src16 = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kSrcWordOff * 2u, peer));
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = peer;
    dst[3] = __cluster_query_shared_rank(peer_hi16);
    dst[4] = (__isClusterShared(peer_lo16) && !__isCtaShared(peer_lo16) &&
              __isClusterShared(peer_hi16) && !__isCtaShared(peer_hi16)) ? 1u : 0u;
    dst[5] = (__cluster_map_shared_rank(peer_lo16, rank) == self_lo16 &&
              __cluster_map_shared_rank(peer_hi16, rank) == self_hi16) ? 1u : 0u;
    dst[6] = kHiHalfIdx * 2u;
    dst[7] = pack16(*peer_lo16, *peer_hi16);
    for (uint32_t i = 0u; i < kSlotHalfs / 2u; ++i) {
      dst[8u + i] = pack16(peer_src16[2u * i], peer_src16[2u * i + 1u]);
    }
    uint32_t pos = 12u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) continue;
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

  run("packed16_boundary_store_2x2x2", k_packed16_boundary_store_2x2x2);
  run("packed16_boundary_load_2x2x2", k_packed16_boundary_load_2x2x2);

  cudaFree(d_out);
  return 0;
}
