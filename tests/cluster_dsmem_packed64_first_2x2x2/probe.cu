// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM aligned 64-bit (uint64_t) peer stores and loads
// at the first aligned 64-bit word (bytes 0..7) with intact neighboring guards (bytes 8..15 and 248..255).
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_packed64_first_2x2x2_probe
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
constexpr uint32_t kFirstQwordIdx = 0u;   // bytes 0..7   (smem[0..1])
constexpr uint32_t kAdjQwordIdx = 1u;     // bytes 8..15  (smem[2..3], adjacent guard)
constexpr uint32_t kStoreQwordOff = 4u;   // bytes 32..63 (smem[8..15])
constexpr uint32_t kSrcQwordOff = 8u;     // bytes 64..95 (smem[16..23])
constexpr uint32_t kLastQwordIdx = 31u;   // bytes 248..255 (smem[62..63], last-qword guard)
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t lo32(uint64_t v) { return static_cast<uint32_t>(v & 0xFFFFFFFFu); }
__device__ __host__ inline uint32_t hi32(uint64_t v) { return static_cast<uint32_t>(v >> 32); }

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE8000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint64_t init_first_q64(uint32_t case_id, uint32_t rank) {
  const uint32_t lo = 0x35000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0013u;
  const uint32_t hi = 0x36000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0026u;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint64_t peer_first_q64(uint32_t sender_rank) {
  const uint32_t lo = 0x6E000000u | ((sender_rank & 0xFu) << 16) | 0x1579u;
  const uint32_t hi = 0x6F000000u | ((sender_rank & 0xFu) << 16) | 0x268Au;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint64_t src_q64(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  const uint32_t lo = 0x55000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0C00u * (i + 1u)) | i;
  const uint32_t hi = 0x56000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0E00u * (i + 1u)) | (i + 0x80u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __host__ inline uint64_t store_q64(uint32_t sender_rank, uint32_t i) {
  const uint32_t lo = 0x75000000u | ((sender_rank & 0xFu) << 16) | (0x0A00u * (i + 1u)) | i;
  const uint32_t hi = 0x76000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i + 0x40u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__global__ void k_packed64_first_word_store_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 1u) & 7u;
  uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = guard_word(0u, rank, w);
    }
    smem64[kFirstQwordIdx] = init_first_q64(0u, rank);
    for (uint32_t i = 0u; i < kSlotQwords; ++i) {
      smem64[kSrcQwordOff + i] = src_q64(0u, rank, i);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t id[8] = {};
  if (threadIdx.x == 0u) {
    uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
    uint64_t* const self_q1 = smem64 + kAdjQwordIdx;
    uint64_t* const self_q31 = smem64 + kLastQwordIdx;
    uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, peer));
    uint64_t* const peer_q1 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q1, peer));
    uint64_t* const peer_q31 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q31, peer));
    uint64_t* const peer_slot = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kStoreQwordOff, peer));
    const uint64_t adj_guard = *peer_q1;
    id[0] = rank;
    id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    id[2] = peer;
    id[3] = __cluster_query_shared_rank(peer_q0);
    id[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
             __isClusterShared(peer_q1) && !__isCtaShared(peer_q1) &&
             __isClusterShared(peer_q31) && !__isCtaShared(peer_q31)) ? 1u : 0u;
    id[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
             __cluster_map_shared_rank(peer_q1, rank) == self_q1) ? 1u : 0u;
    id[6] = lo32(adj_guard);
    id[7] = hi32(adj_guard);
    *peer_q0 = peer_first_q64(rank);
    for (uint32_t i = 0u; i < kSlotQwords; ++i) {
      peer_slot[i] = store_q64(rank, i);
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

__global__ void k_packed64_first_word_load_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t peer = (rank + 7u) & 7u;
  uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      smem[w] = guard_word(1u, rank, w);
    }
    smem64[kFirstQwordIdx] = init_first_q64(1u, rank);
    for (uint32_t i = 0u; i < kSlotQwords; ++i) {
      smem64[kSrcQwordOff + i] = src_q64(1u, rank, i);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
    uint64_t* const self_q1 = smem64 + kAdjQwordIdx;
    uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, peer));
    uint64_t* const peer_q1 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q1, peer));
    uint64_t* const peer_src = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kSrcQwordOff, peer));
    const uint64_t q0 = *peer_q0;
    const uint64_t q1 = *peer_q1;
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = peer;
    dst[3] = __cluster_query_shared_rank(peer_q0);
    dst[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
              __isClusterShared(peer_q1) && !__isCtaShared(peer_q1)) ? 1u : 0u;
    dst[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
              __cluster_map_shared_rank(peer_q1, rank) == self_q1) ? 1u : 0u;
    dst[6] = lo32(q0);
    dst[7] = hi32(q0);
    dst[8] = lo32(q1);
    dst[9] = hi32(q1);
    for (uint32_t i = 0u; i < kSlotQwords; ++i) {
      const uint64_t v = peer_src[i];
      dst[10u + i * 2u] = lo32(v);
      dst[11u + i * 2u] = hi32(v);
    }
    for (uint32_t w = 10u; w < kSmemWords; ++w) {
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
  run_case("packed64_first_word_store_2x2x2", k_packed64_first_word_store_2x2x2);
  run_case("packed64_first_word_load_2x2x2", k_packed64_first_word_load_2x2x2);
  return 0;
}
