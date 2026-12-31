// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM aligned 64-bit (uint64_t) peer stores and loads
// at the last full 64-bit word (bytes 248..255) and first 64-bit word (bytes 0..7) with intact guards.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_packed64_2x2x2_probe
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
constexpr uint32_t kSlotQwords = 4u;
constexpr uint32_t kStoreQwordOff = 4u;
constexpr uint32_t kSrcQwordOff = 8u;
constexpr uint32_t kFirstQwordIdx = 0u;
constexpr uint32_t kLastQwordIdx = 31u;
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE7000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint64_t first_q64(uint32_t case_id, uint32_t rank) {
  const uint32_t lo = 0x31000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0011u;
  const uint32_t hi = 0x32000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0022u;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint64_t init_last_q64(uint32_t case_id, uint32_t rank) {
  const uint32_t lo = 0x41000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x003Eu;
  const uint32_t hi = 0x42000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x003Fu;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint64_t peer_last_q64(uint32_t sender_rank) {
  const uint32_t lo = 0x6A000000u | ((sender_rank & 0xFu) << 16) | 0x1357u;
  const uint32_t hi = 0x6B000000u | ((sender_rank & 0xFu) << 16) | 0x2468u;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint64_t src_q64(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  const uint32_t lo = 0x51000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0C00u * (i + 1u)) | i;
  const uint32_t hi = 0x52000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0E00u * (i + 1u)) | (i + 0x80u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint64_t store_q64(uint32_t sender_rank, uint32_t i) {
  const uint32_t lo = 0x71000000u | ((sender_rank & 0xFu) << 16) | (0x0A00u * (i + 1u)) | i;
  const uint32_t hi = 0x72000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i + 0x40u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint32_t lo32(uint64_t v) { return static_cast<uint32_t>(v & 0xFFFFFFFFu); }
__device__ __host__ inline uint32_t hi32(uint64_t v) { return static_cast<uint32_t>(v >> 32); }

__global__ void k_packed64_boundary_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 1u) & 7u;

  if (threadIdx.x == 0u) {
    uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
    for (uint32_t w = 0u; w < kSmemWords; ++w) smem[w] = guard_word(0u, rank, w);
    smem64[kFirstQwordIdx] = first_q64(0u, rank);
    for (uint32_t q = 0u; q < kSlotQwords; ++q) smem64[kSrcQwordOff + q] = src_q64(0u, rank, q);
    smem64[kLastQwordIdx] = init_last_q64(0u, rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
    uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
    uint64_t* const self_q31 = smem64 + kLastQwordIdx;
    uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, peer));
    uint64_t* const peer_q31 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q31, peer));
    uint64_t* const peer_slot64 = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kStoreQwordOff, peer));
    const uint64_t q0_val = *peer_q0;
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = peer;
    id[3] = __cluster_query_shared_rank(peer_q31);
    id[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
             __isClusterShared(peer_q31) && !__isCtaShared(peer_q31)) ? 1u : 0u;
    id[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
             __cluster_map_shared_rank(peer_q31, rank) == self_q31) ? 1u : 0u;
    id[6] = lo32(q0_val);
    id[7] = hi32(q0_val);
    for (uint32_t q = 0u; q < kSlotQwords; ++q) peer_slot64[q] = store_q64(rank, q);
    *peer_q31 = peer_last_q64(rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kWordsPerBlock;
    for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_packed64_boundary_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 7u) & 7u;

  if (threadIdx.x == 0u) {
    uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
    for (uint32_t w = 0u; w < kSmemWords; ++w) smem[w] = guard_word(1u, rank, w);
    smem64[kFirstQwordIdx] = first_q64(1u, rank);
    for (uint32_t q = 0u; q < kSlotQwords; ++q) smem64[kSrcQwordOff + q] = src_q64(1u, rank, q);
    smem64[kLastQwordIdx] = init_last_q64(1u, rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
    uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
    uint64_t* const self_q31 = smem64 + kLastQwordIdx;
    uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, peer));
    uint64_t* const peer_q31 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q31, peer));
    uint64_t* const peer_src64 = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kSrcQwordOff, peer));
    const uint64_t q31_val = *peer_q31;
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = peer;
    dst[3] = __cluster_query_shared_rank(peer_q31);
    dst[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
              __isClusterShared(peer_q31) && !__isCtaShared(peer_q31)) ? 1u : 0u;
    dst[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
              __cluster_map_shared_rank(peer_q31, rank) == self_q31) ? 1u : 0u;
    dst[6] = lo32(q31_val);
    dst[7] = hi32(q31_val);
    for (uint32_t q = 0u; q < kSlotQwords; ++q) {
      const uint64_t v = peer_src64[q];
      dst[8u + 2u * q] = lo32(v);
      dst[8u + 2u * q + 1u] = hi32(v);
    }
    uint32_t pos = 16u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kSrcQwordOff * 2u && w < (kSrcQwordOff + kSlotQwords) * 2u) continue;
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

  run("packed64_boundary_store_2x2x2", k_packed64_boundary_store_2x2x2);
  run("packed64_boundary_load_2x2x2", k_packed64_boundary_load_2x2x2);

  cudaFree(d_out);
  return 0;
}
