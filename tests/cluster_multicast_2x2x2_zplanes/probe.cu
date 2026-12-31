// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a probe for portable 2x2x2 cross-z-plane multicast rank encoding and sparse delivery.
// Compile: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_121a probe.cu -o cluster_multicast_2x2x2_zplanes_probe
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern __shared__ uint32_t smem[];

namespace {
constexpr uint32_t kRanks = 8u;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kFirstDataWord = 4u;
constexpr uint32_t kDumpWords = kSmemWords - kFirstDataWord;
constexpr uint32_t kPayloadWords = 8u;
constexpr uint32_t kEncodeWordsPerBlock = 20u;

__device__ __host__ inline uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t word_idx) {
  const uint32_t rx = rank & 1u, ry = (rank >> 1) & 1u, rz = (rank >> 2) & 1u;
  return 0xC5000000u | ((case_id & 0xFu) << 20) | ((rz & 1u) << 19) | ((ry & 1u) << 18) | ((rx & 1u) << 17) |
         ((rank & 0x7u) << 12) | (word_idx & 0xFFFu);
}

__device__ __host__ inline uint32_t payload_word(uint32_t case_id, uint32_t sender_rank, uint32_t i) {
  return 0x6B000000u | ((case_id & 0xFu) << 20) | ((sender_rank & 0xFu) << 16) | (0x1300u * (i + 1u)) | (i & 0xFFu);
}

__device__ __forceinline__ uint32_t in_shared(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ready_for(uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(in_shared(smem)) : "memory");
  asm volatile("{ .reg .b64 t; mbarrier.arrive.expect_tx.shared::cta.b64 t, [%0], %1; }" ::"r"(in_shared(smem)),
               "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void multicast_32b(uint32_t* to, const uint32_t* from, uint32_t mask) {
  const uint2 a = __cluster_map_shared_multicast(to, mask);
  const uint2 b = __cluster_map_shared_multicast(smem, mask);
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
      "[%0], [%1], 32, [%2], %3;" ::"r"(a.x),
      "l"(from), "r"(b.x), "h"(static_cast<uint16_t>(a.y))
      : "memory");
}

__device__ __forceinline__ void await_all() {
  uint32_t done = 0u;
  while (!done) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.b32 %0, 1, 0, p; }"
                 : "=r"(done)
                 : "r"(in_shared(smem))
                 : "memory");
  }
}

__global__ void k_encode_2x2x2(uint32_t* out) {
  if (threadIdx.x != 0u) return;
  const uint32_t rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  const uint32_t cross_z_peer = rel.x + 2u * (rel.y + 2u * (rel.z ^ 1u));
  uint8_t* const base = reinterpret_cast<uint8_t*>(smem);
  const void* ptrs[4] = {
      base + 0u,
      base + (kSmemBytes - 1u),
      __cluster_map_shared_rank(base + 0u, cross_z_peer),
      __cluster_map_shared_rank(base + (kSmemBytes - 1u), cross_z_peer),
  };
  const uint32_t masks[2] = {0x5Au, 0xA5u};
  uint32_t* o = out + rank * kEncodeWordsPerBlock;
  uint32_t idx = 0u;
  o[idx++] = rank;
  o[idx++] = rel.x;
  o[idx++] = rel.y;
  o[idx++] = rel.z;
  for (int pi = 0; pi < 4; ++pi) {
    for (int mi = 0; mi < 2; ++mi) {
      const uint2 m = __cluster_map_shared_multicast(ptrs[pi], masks[mi]);
      o[idx++] = m.x;
      o[idx++] = m.y;
    }
  }
}

__global__ void k_delivery_2x2x2(uint32_t* out, const uint32_t* payload, uint32_t case_id,
                                 uint32_t sender_rank, uint32_t dest_mask, uint32_t slot_word_off) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const bool is_dest = ((dest_mask >> rank) & 1u) != 0u;
  if (threadIdx.x == 0u) {
    for (uint32_t w = kFirstDataWord; w < kSmemWords; ++w) smem[w] = guard_word(case_id, rank, w);
    if (is_dest) ready_for(kPayloadWords * sizeof(uint32_t));
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (rank == sender_rank && threadIdx.x == 5u) {
    multicast_32b(smem + slot_word_off, payload, dest_mask);
  }
  __syncwarp();
  if (is_dest && threadIdx.x == 0u) await_all();

  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0u) {
    uint32_t* const dst = out + rank * kDumpWords;
    for (uint32_t i = 0u; i < kDumpWords; ++i) dst[i] = smem[kFirstDataWord + i];
  }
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
  uint32_t* d_out = nullptr;
  uint32_t* d_payload = nullptr;
  if (cudaMalloc(&d_out, kRanks * kDumpWords * sizeof(uint32_t)) != cudaSuccess ||
      cudaMalloc(&d_payload, kPayloadWords * sizeof(uint32_t)) != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }

  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {2u, 2u, 2u};
  cudaLaunchConfig_t cfg = {dim3(2u, 2u, 2u), dim3(32u, 1u, 1u), kSmemBytes, nullptr, &attr, 1u};

  {
    const size_t n = kRanks * kEncodeWordsPerBlock;
    cudaMemset(d_out, 0, n * sizeof(uint32_t));
    const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_encode_2x2x2, d_out);
    const cudaError_t e2 = cudaDeviceSynchronize();
    std::vector<uint32_t> host(n, 0u);
    if (e1 == cudaSuccess && e2 == cudaSuccess) cudaMemcpy(host.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    print_case("encode_2x2x2_zplanes", e1, e2, host);
  }

  struct DeliveryCase {
    const char* name;
    uint32_t case_id;
    uint32_t sender_rank;
    uint32_t dest_mask;
    uint32_t slot_word_off;
  };
  const DeliveryCase cases[] = {
      {"delivery_z_0x5A", 0u, 1u, 0x5Au, 8u},
      {"delivery_z_0xA5", 1u, 5u, 0xA5u, 16u},
  };
  for (const DeliveryCase& c : cases) {
    uint32_t h_payload[kPayloadWords];
    for (uint32_t i = 0u; i < kPayloadWords; ++i) h_payload[i] = payload_word(c.case_id, c.sender_rank, i);
    cudaMemcpy(d_payload, h_payload, sizeof h_payload, cudaMemcpyHostToDevice);
    const size_t n = kRanks * kDumpWords;
    cudaMemset(d_out, 0, n * sizeof(uint32_t));
    const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_delivery_2x2x2, d_out, d_payload, c.case_id,
                                              c.sender_rank, c.dest_mask, c.slot_word_off);
    const cudaError_t e2 = cudaDeviceSynchronize();
    std::vector<uint32_t> host(n, 0u);
    if (e1 == cudaSuccess && e2 == cudaSuccess) cudaMemcpy(host.data(), d_out, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    print_case(c.name, e1, e2, host);
  }

  cudaFree(d_payload);
  cudaFree(d_out);
  return 0;
}
