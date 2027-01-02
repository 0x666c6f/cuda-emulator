// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM byte-width (uint8_t) peer stores and loads
// at byte offset 1 (middle byte of smem[0]) with adjacent bytes 0, 2, 3 preserved as intact guards.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_packed8_byte1_2x2x2_probe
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
constexpr uint32_t kGuardB0 = 0u;        // byte 0 of smem[0] (guard)
constexpr uint32_t kByte1Idx = 1u;       // byte 1 of smem[0] (exchanged)
constexpr uint32_t kGuardB2 = 2u;        // byte 2 of smem[0] (guard)
constexpr uint32_t kGuardB3 = 3u;        // byte 3 of smem[0] (guard)
constexpr uint32_t kStoreByteOff = 32u;  // bytes 32..39 (smem[8..9])
constexpr uint32_t kSrcByteOff = 64u;    // bytes 64..71 (smem[16..17])
constexpr uint32_t kLastByteIdx = 255u;  // byte 255 of smem[63] (far-end guard)
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  const uint32_t b3 = 0xEDu;
  const uint32_t b2 = 0x80u | ((case_id & 0x7u) << 4) | (rank & 0xFu);
  const uint32_t b1 = (w + 0x41u) & 0xFFu;
  const uint32_t b0 = (w + 0x19u) & 0xFFu;
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __host__ inline uint8_t init_b1(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>(0x34u | ((case_id & 0x3u) << 3) | (rank & 0x7u));
}

__device__ __host__ inline uint8_t peer_b1(uint32_t sender_rank) {
  return static_cast<uint8_t>(0x64u | ((sender_rank & 0x7u) << 1) | 0x01u);
}

__device__ __host__ inline uint8_t src_b8(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint8_t>(0x54u + (case_id * 64u) + (owner_rank * 8u) + i);
}

__device__ __host__ inline uint8_t store_b8(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint8_t>(0xA4u + (sender_rank * 8u) + i);
}

__global__ void k_packed8_byte1_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 1u) & 7u;
  uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = guard_word(0u, rank, w);
    }
    smem8[kByte1Idx] = init_b1(0u, rank);
    for (uint32_t i = 0u; i < kSlotBytes; ++i) {
      smem8[kSrcByteOff + i] = src_b8(0u, rank, i);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint8_t* const self_b0 = smem8 + kGuardB0;
    uint8_t* const self_b1 = smem8 + kByte1Idx;
    uint8_t* const self_b2 = smem8 + kGuardB2;
    uint8_t* const self_b3 = smem8 + kGuardB3;
    uint8_t* const self_b255 = smem8 + kLastByteIdx;
    uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
    uint8_t* const peer_byte1 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b1, peer));
    uint8_t* const peer_b2 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b2, peer));
    uint8_t* const peer_b3 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b3, peer));
    uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
    uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
    uint8_t* const peer_slot = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kStoreByteOff, peer));
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = peer;
    id[3] = __cluster_query_shared_rank(peer_byte1);
    id[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
             __isClusterShared(peer_byte1) && !__isCtaShared(peer_byte1) &&
             __isClusterShared(peer_b2) && !__isCtaShared(peer_b2) &&
             __isClusterShared(peer_b3) && !__isCtaShared(peer_b3)) ? 1u : 0u;
    id[5] = (__cluster_map_shared_rank(peer_byte1, rank) == self_b1 &&
             __cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
             __cluster_map_shared_rank(peer_b2, rank) == self_b2) ? 1u : 0u;
    id[6] = (static_cast<uint32_t>(*peer_b0)) |
            (static_cast<uint32_t>(*peer_b2) << 8) |
            (static_cast<uint32_t>(*peer_b3) << 16) |
            (static_cast<uint32_t>(*peer_b255) << 24);
    id[7] = *peer_w1;
    *peer_byte1 = peer_b1(rank);
    for (uint32_t i = 0u; i < kSlotBytes; ++i) {
      peer_slot[i] = store_b8(rank, i);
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

__global__ void k_packed8_byte1_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 7u) & 7u;
  uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = guard_word(1u, rank, w);
    }
    smem8[kByte1Idx] = init_b1(1u, rank);
    for (uint32_t i = 0u; i < kSlotBytes; ++i) {
      smem8[kSrcByteOff + i] = src_b8(1u, rank, i);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint8_t* const self_b0 = smem8 + kGuardB0;
    uint8_t* const self_b1 = smem8 + kByte1Idx;
    uint8_t* const self_b2 = smem8 + kGuardB2;
    uint8_t* const self_b3 = smem8 + kGuardB3;
    uint8_t* const self_b255 = smem8 + kLastByteIdx;
    uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
    uint8_t* const peer_byte1 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b1, peer));
    uint8_t* const peer_b2 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b2, peer));
    uint8_t* const peer_b3 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b3, peer));
    uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
    uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
    uint8_t* const peer_src = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kSrcByteOff, peer));
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = peer;
    dst[3] = __cluster_query_shared_rank(peer_byte1);
    dst[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
              __isClusterShared(peer_byte1) && !__isCtaShared(peer_byte1) &&
              __isClusterShared(peer_b2) && !__isCtaShared(peer_b2) &&
              __isClusterShared(peer_b3) && !__isCtaShared(peer_b3)) ? 1u : 0u;
    dst[5] = (__cluster_map_shared_rank(peer_byte1, rank) == self_b1 &&
              __cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
              __cluster_map_shared_rank(peer_b2, rank) == self_b2) ? 1u : 0u;
    dst[6] = (static_cast<uint32_t>(*peer_b0)) |
             (static_cast<uint32_t>(*peer_byte1) << 8) |
             (static_cast<uint32_t>(*peer_b2) << 16) |
             (static_cast<uint32_t>(*peer_b3) << 24);
    dst[7] = (static_cast<uint32_t>(*peer_b255)) | ((*peer_w1 & 0x00FFFFFFu) << 8);
    for (uint32_t i = 0u; i < 2u; ++i) {
      dst[8u + i] = static_cast<uint32_t>(peer_src[i * 4u + 0u]) |
                    (static_cast<uint32_t>(peer_src[i * 4u + 1u]) << 8) |
                    (static_cast<uint32_t>(peer_src[i * 4u + 2u]) << 16) |
                    (static_cast<uint32_t>(peer_src[i * 4u + 3u]) << 24);
    }
    for (uint32_t w = 2u; w < kSmemWords; ++w) {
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
  run_case("packed8_byte1_store_2x2x2", k_packed8_byte1_store_2x2x2);
  run_case("packed8_byte1_load_2x2x2", k_packed8_byte1_load_2x2x2);
  return 0;
}
