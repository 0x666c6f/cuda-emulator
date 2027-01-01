// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM aligned 16-bit (uint16_t) peer stores and loads
// at the upper halfword of smem[0] (byte offset 2, bytes 2..3) with the lower halfword (bytes 0..1)
// used as an intact guard.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_packed16_upper_2x2x2_probe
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
constexpr uint32_t kSlotHalves = 8u;
constexpr uint32_t kGuardLowHalfIdx = 0u;  // bytes 0..1   (low halfword of smem[0], intact guard)
constexpr uint32_t kUpperHalfIdx = 1u;     // bytes 2..3   (high halfword of smem[0], exchanged)
constexpr uint32_t kStoreHalfOff = 16u;    // bytes 32..47 (smem[8..11])
constexpr uint32_t kSrcHalfOff = 32u;      // bytes 64..79 (smem[16..19])
constexpr uint32_t kLastHalfIdx = 127u;    // bytes 254..255 (high halfword of smem[63], far-end guard)
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  const uint32_t hi = 0xEB00u | ((case_id & 0xFu) << 4) | (rank & 0xFu);
  const uint32_t lo = ((0x40u | ((case_id & 0x3u) << 4) | (rank & 0xFu)) << 8) | ((w + 0x27u) & 0xFFu);
  return lo | (hi << 16);
}

__device__ __host__ inline uint16_t init_upper_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0x3C00u | ((case_id & 0xFu) << 4) | (rank & 0xFu));
}

__device__ __host__ inline uint16_t peer_upper_h16(uint32_t sender_rank) {
  return static_cast<uint16_t>(0x6E00u | ((sender_rank & 0xFu) << 4) | 0x0009u);
}

__device__ __host__ inline uint16_t src_h16(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint16_t>(0x5C00u | ((case_id & 0xFu) << 7) | ((owner_rank & 0xFu) << 3) | (i & 0x7u));
}

__device__ __host__ inline uint16_t store_h16(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint16_t>(0x7C00u | ((sender_rank & 0xFu) << 4) | (i & 0xFu));
}

__global__ void k_packed16_upper_half_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 1u) & 7u;
  uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = guard_word(0u, rank, w);
    }
    smem16[kUpperHalfIdx] = init_upper_h16(0u, rank);
    for (uint32_t i = 0u; i < kSlotHalves; ++i) {
      smem16[kSrcHalfOff + i] = src_h16(0u, rank, i);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint16_t* const self_h0 = smem16 + kGuardLowHalfIdx;
    uint16_t* const self_h1 = smem16 + kUpperHalfIdx;
    uint16_t* const self_h127 = smem16 + kLastHalfIdx;
    uint16_t* const peer_h0 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h0, peer));
    uint16_t* const peer_h1 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h1, peer));
    uint16_t* const peer_h127 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h127, peer));
    uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
    uint16_t* const peer_slot = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kStoreHalfOff, peer));
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = peer;
    id[3] = __cluster_query_shared_rank(peer_h1);
    id[4] = (__isClusterShared(peer_h0) && !__isCtaShared(peer_h0) &&
             __isClusterShared(peer_h1) && !__isCtaShared(peer_h1) &&
             __isClusterShared(peer_h127) && !__isCtaShared(peer_h127)) ? 1u : 0u;
    id[5] = (__cluster_map_shared_rank(peer_h1, rank) == self_h1 &&
             __cluster_map_shared_rank(peer_h0, rank) == self_h0) ? 1u : 0u;
    id[6] = static_cast<uint32_t>(*peer_h0) | (static_cast<uint32_t>(*peer_h127) << 16);
    id[7] = *peer_w1;
    *peer_h1 = peer_upper_h16(rank);
    for (uint32_t i = 0u; i < kSlotHalves; ++i) {
      peer_slot[i] = store_h16(rank, i);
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

__global__ void k_packed16_upper_half_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 7u) & 7u;
  uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = guard_word(1u, rank, w);
    }
    smem16[kUpperHalfIdx] = init_upper_h16(1u, rank);
    for (uint32_t i = 0u; i < kSlotHalves; ++i) {
      smem16[kSrcHalfOff + i] = src_h16(1u, rank, i);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint16_t* const self_h0 = smem16 + kGuardLowHalfIdx;
    uint16_t* const self_h1 = smem16 + kUpperHalfIdx;
    uint16_t* const self_h127 = smem16 + kLastHalfIdx;
    uint16_t* const peer_h0 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h0, peer));
    uint16_t* const peer_h1 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h1, peer));
    uint16_t* const peer_h127 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h127, peer));
    uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
    uint16_t* const peer_src = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kSrcHalfOff, peer));
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = peer;
    dst[3] = __cluster_query_shared_rank(peer_h1);
    dst[4] = (__isClusterShared(peer_h0) && !__isCtaShared(peer_h0) &&
              __isClusterShared(peer_h1) && !__isCtaShared(peer_h1)) ? 1u : 0u;
    dst[5] = (__cluster_map_shared_rank(peer_h1, rank) == self_h1 &&
              __cluster_map_shared_rank(peer_h0, rank) == self_h0) ? 1u : 0u;
    dst[6] = static_cast<uint32_t>(*peer_h0) | (static_cast<uint32_t>(*peer_h1) << 16);
    dst[7] = static_cast<uint32_t>(*peer_h127) | ((*peer_w1 & 0xFFFFu) << 16);
    for (uint32_t i = 0u; i < 4u; ++i) {
      dst[8u + i] = static_cast<uint32_t>(peer_src[i * 2u]) |
                    (static_cast<uint32_t>(peer_src[i * 2u + 1u]) << 16);
    }
    for (uint32_t w = 4u; w < kSmemWords; ++w) {
      dst[8u + w] = smem[w];
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

void run_case(const char* name, void (*fn)(uint32_t*)) {
  const size_t n = kRanks * kWordsPerBlock;
  uint32_t* d_out = nullptr;
  ck(cudaMalloc(&d_out, n * sizeof(uint32_t)), "cudaMalloc");
  ck(cudaMemset(d_out, 0, n * sizeof(uint32_t)), "cudaMemset");

  cudaLaunchAttribute attr[1] = {};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kDimX;
  attr[0].val.clusterDim.y = kDimY;
  attr[0].val.clusterDim.z = kDimZ;

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kDimX, kDimY, kDimZ);
  cfg.blockDim = dim3(32, 1, 1);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  ck(cudaLaunchKernelEx(&cfg, fn, d_out), name);
  ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  std::vector<uint32_t> h(n);
  ck(cudaMemcpy(h.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
  ck(cudaFree(d_out), "cudaFree");

  std::printf("CASE %s %zu\n", name, n);
  for (size_t i = 0; i < n; ++i) {
    std::printf("%08x%c", h[i], ((i + 1u) % 8u == 0u || i + 1u == n) ? '\n' : ' ');
  }
}
}  // namespace

int main() {
  run_case("packed16_upper_half_store_2x2x2", k_packed16_upper_half_store_2x2x2);
  run_case("packed16_upper_half_load_2x2x2", k_packed16_upper_half_load_2x2x2);
  return 0;
}
