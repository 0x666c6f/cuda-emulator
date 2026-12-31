// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 DSMEM two-epoch peer exchange reusing the same
// shared slot (smem[8..15] + byte 255) across cluster barriers with distinct per-epoch sentinels.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_dsmem_two_epoch_2x2x2_probe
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
constexpr uint32_t kSlotOff = 8u;
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255
constexpr uint32_t kWordsPerBlock = 72u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE2000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

__device__ __host__ inline uint32_t epoch_word(uint32_t epoch, uint32_t owner_rank, uint32_t i) {
  const uint32_t prefix = (epoch == 0u) ? 0x71000000u : 0x72000000u;
  return prefix | ((owner_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

__device__ __host__ inline uint32_t first_byte_val(uint32_t case_id, uint32_t rank) {
  return (0x43u + 29u * case_id + 17u * rank) & 0xFFu;
}

__device__ __host__ inline uint32_t init_last_byte_val(uint32_t case_id, uint32_t rank) {
  return (0xCFu + 23u * case_id + 19u * rank) & 0xFFu;
}

__device__ __host__ inline uint32_t epoch_last_tag(uint32_t epoch, uint32_t sender_rank) {
  return (epoch == 0u) ? ((0xA1u + 13u * sender_rank) & 0xFFu)
                       : ((0x53u + 17u * sender_rank) & 0xFFu);
}

__device__ __host__ inline uint32_t first_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_byte_val(case_id, rank);
}

__device__ __host__ inline uint32_t last_guard_word_with_tag(uint32_t case_id, uint32_t rank, uint32_t tag) {
  return (guard_word(case_id, rank, kSmemWords - 1u) & 0x00FFFFFFu) | ((tag & 0xFFu) << 24);
}

__global__ void k_two_epoch_store_reuse_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t p0 = rank ^ 1u;
  const uint32_t p1 = rank ^ 4u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) smem[w] = first_guard_word(0u, rank);
      else if (w == kSmemWords - 1u) smem[w] = last_guard_word_with_tag(0u, rank, init_last_byte_val(0u, rank));
      else smem[w] = guard_word(0u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
    uint32_t* const peer0_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p0));
    uint8_t* const peer0_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p0));
    for (uint32_t i = 0u; i < kSlotWords; ++i) peer0_slot[i] = epoch_word(0u, rank, i);
    *peer0_last = static_cast<uint8_t>(epoch_last_tag(0u, rank));
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t e0_first = 0u, e0_last_w = 0u, e0_tag = 0u;
  if (threadIdx.x == 0u) {
    const uint8_t* const self_last = reinterpret_cast<const uint8_t*>(smem) + kLastByteOff;
    e0_first = smem[kSlotOff];
    e0_last_w = smem[kSlotOff + kSlotWords - 1u];
    e0_tag = uint32_t(*self_last);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t p1_first_byte = 0u;
  if (threadIdx.x == 0u) {
    uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
    uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
    uint8_t* const peer1_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, p1));
    uint32_t* const peer1_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p1));
    uint8_t* const peer1_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p1));
    p1_first_byte = uint32_t(*peer1_first);
    for (uint32_t i = 0u; i < kSlotWords; ++i) peer1_slot[i] = epoch_word(1u, rank, i);
    *peer1_last = static_cast<uint8_t>(epoch_last_tag(1u, rank));
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    const uint8_t* const self_last = reinterpret_cast<const uint8_t*>(smem) + kLastByteOff;
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = p0;
    dst[3] = p1;
    dst[4] = e0_first;
    dst[5] = e0_last_w;
    dst[6] = e0_tag;
    dst[7] = p1_first_byte | (uint32_t(*self_last) << 8);
    for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
  }
}

__global__ void k_two_epoch_load_reuse_2x2x2(uint32_t* out) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t p0 = rank ^ 1u;
  const uint32_t p1 = rank ^ 4u;

  if (threadIdx.x == 0u) {
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) smem[w] = first_guard_word(1u, rank);
      else if (w >= kSlotOff && w < kSlotOff + kSlotWords) smem[w] = epoch_word(0u, rank, w - kSlotOff);
      else if (w == kSmemWords - 1u) smem[w] = last_guard_word_with_tag(1u, rank, epoch_last_tag(0u, rank));
      else smem[w] = guard_word(1u, rank, w);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t e0_first = 0u, e0_last_w = 0u, e0_tag = 0u;
  if (threadIdx.x == 0u) {
    uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
    uint32_t* const peer0_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p0));
    uint8_t* const peer0_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p0));
    e0_first = peer0_slot[0];
    e0_last_w = peer0_slot[kSlotWords - 1u];
    e0_tag = uint32_t(*peer0_last);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
    for (uint32_t i = 0u; i < kSlotWords; ++i) smem[kSlotOff + i] = epoch_word(1u, rank, i);
    *self_last = static_cast<uint8_t>(epoch_last_tag(1u, rank));
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
    uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
    uint8_t* const peer1_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, p1));
    uint8_t* const peer1_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p1));
    uint32_t* const peer1_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p1));
    uint32_t* const dst = out + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
    dst[2] = p0;
    dst[3] = p1;
    dst[4] = e0_first;
    dst[5] = e0_last_w;
    dst[6] = e0_tag;
    dst[7] = uint32_t(*peer1_first) | (uint32_t(*peer1_last) << 8);
    for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer1_slot[i];
    uint32_t pos = 16u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kSlotOff && w < kSlotOff + kSlotWords) continue;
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

  run("two_epoch_store_reuse_2x2x2", k_two_epoch_store_reuse_2x2x2);
  run("two_epoch_load_reuse_2x2x2", k_two_epoch_load_reuse_2x2x2);

  cudaFree(d_out);
  return 0;
}
