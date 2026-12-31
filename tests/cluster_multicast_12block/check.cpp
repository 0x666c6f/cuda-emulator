// SPDX-License-Identifier: Apache-2.0
// Multicast through __cluster_map_shared_multicast in a 12-block cluster, the non-portable size a GB10 runs once the
// kernel allows it. One rank sends 32 bytes to the same offset in every block of a mask with bits 8 to 11, which a
// portable cluster of 8 blocks never has. Every block records its data words, guards included, and the sender
// records the uint2 that __cluster_map_shared_multicast gave it. The control folds ranks 8 to 11 of the mask onto
// ranks 4 to 7, as a mask field of 8 bits would: the mask stays non-empty, and every case delivers elsewhere.
//
// The same file builds for both sides: nvcc compiles it for a GB10, where cp.async.bulk ... multicast::cluster
// delivers the bytes and an mbarrier counts them; the host compiler builds it for the emulator, where the sender
// resolves each block of the mask with emu::cluster_multicast_target, as tests/cluster_multicast_2x2x1_probe does.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kRanks = 12;
constexpr uint32_t kWords = 32;       // 128 bytes of shared memory per block
constexpr uint32_t kFirstData = 4;    // words 0..3: the mbarrier, then 16-byte alignment
constexpr uint32_t kPayload = 8;      // 32 bytes
constexpr uint32_t kSlot = 12;        // the payload lands in words 12..19, 16-byte aligned
constexpr uint32_t kRecord = kWords - kFirstData + 2;  // data words, then the sender's uint2

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

struct Case {
  const char* name;
  uint32_t sender;
  uint32_t mask;
};
constexpr Case kCases[] = {
    {"high-ranks", 0, 0xF00},  // only ranks 8..11
    {"sparse", 11, 0xA5A},     // ranks 1, 3, 4, 6, 9, 11: the sender too
    {"all", 5, 0xFFF},
    {"one-high", 2, 0x800},    // rank 11 alone
};
constexpr uint32_t kCaseCount = sizeof kCases / sizeof kCases[0];

__host__ __device__ uint32_t guard(uint32_t c, uint32_t rank, uint32_t word) { return 0xC3000000u | (c << 20) | (rank << 12) | word; }
__host__ __device__ uint32_t payload_word(uint32_t c, uint32_t i) { return 0x4A000000u | (c << 16) | (0x1100u * (i + 1)) | i; }

#ifdef __CUDACC__
__device__ uint32_t in_shared(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#endif

// Prepares the block to receive 32 bytes: an mbarrier on a GB10, a byte count in word 0 on the emulator.
__device__ void expect_payload() {
#ifdef __CUDACC__
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(in_shared(smem)) : "memory");
  asm volatile("{ .reg .b64 t; mbarrier.arrive.expect_tx.shared::cta.b64 t, [%0], %1; }" ::"r"(in_shared(smem)),
               "r"(uint32_t(kPayload * 4))
               : "memory");
#else
  smem[0] = kPayload * 4;
#endif
}

__device__ uint2 send(const uint32_t* payload, uint32_t mask) {
  const uint2 to = __cluster_map_shared_multicast(smem + kSlot, mask);
  const uint2 bar = __cluster_map_shared_multicast(smem, mask);
#ifdef __CUDACC__
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], 32, [%2], %3;" ::"r"(to.x),
      "l"(payload), "r"(bar.x), "h"(static_cast<uint16_t>(to.y))
      : "memory");
#else
  for (uint32_t r = 0; r < kRanks; ++r) {
    if (void* const dst = emu::cluster_multicast_target(to, r)) {
      std::memcpy(dst, payload, kPayload * 4);
      __threadfence_cluster();
    }
    if (void* const counter = emu::cluster_multicast_target(bar, r)) atomicAdd(static_cast<uint32_t*>(counter), uint32_t(-int32_t(kPayload * 4)));
  }
#endif
  return to;
}

__device__ void await_payload() {
#ifdef __CUDACC__
  uint32_t done = 0;
  while (!done) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.b32 %0, 1, 0, p; }"
                 : "=r"(done)
                 : "r"(in_shared(smem))
                 : "memory");
  }
#else
  while (*(volatile uint32_t*)smem) __threadfence_cluster();
  __threadfence_cluster();
#endif
}

KERNEL void multicast_kernel(uint32_t* out, const uint32_t* payload, uint32_t c, uint32_t sender, uint32_t mask) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const bool receives = (mask >> rank) & 1u;
  uint32_t* const mine = out + (blockIdx.x * kRecord);
  if (threadIdx.x == 0) {
    for (uint32_t w = kFirstData; w < kWords; ++w) smem[w] = guard(c, rank, w);
    if (receives) expect_payload();
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (rank == sender && threadIdx.x == 0) {
    const uint2 to = send(payload, mask);
    mine[kRecord - 2] = to.x;
    mine[kRecord - 1] = to.y;
  }
  __syncwarp();
  if (receives && threadIdx.x == 0) await_payload();
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (uint32_t w = kFirstData; w < kWords; ++w) mine[w - kFirstData] = smem[w];
  }
}

#ifdef __CUDACC__
void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}
#endif

// Runs one case on 2 clusters (24 blocks) and gives every block's record.
std::vector<uint32_t> run(uint32_t c, uint32_t mask) {
  std::vector<uint32_t> out(2 * kRanks * kRecord, 0), payload(kPayload);
  for (uint32_t i = 0; i < kPayload; ++i) payload[i] = payload_word(c, i);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kRanks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(2 * kRanks), dim3(32), kWords * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t *d_out = nullptr, *d_payload = nullptr;
  require(cudaMalloc(&d_out, out.size() * 4), "allocate");
  require(cudaMalloc(&d_payload, kPayload * 4), "allocate payload");
  require(cudaMemset(d_out, 0, out.size() * 4), "clear");
  require(cudaMemcpy(d_payload, payload.data(), kPayload * 4, cudaMemcpyHostToDevice), "payload");
  require(cudaFuncSetAttribute(multicast_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "allow 12-block clusters");
  require(cudaLaunchKernelEx(&cfg, multicast_kernel, d_out, (const uint32_t*)d_payload, c, kCases[c].sender, mask), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost), "read");
  cudaFree(d_out);
  cudaFree(d_payload);
#else
  emu::blocks_together(kRanks, region);
  emu::non_portable_clusters(multicast_kernel, true);  // what cudaFuncSetAttribute(..., cudaFuncAttributeNonPortableClusterSizeAllowed, 1) sets
  if (cudaLaunchKernelEx(&cfg, multicast_kernel, out.data(), (const uint32_t*)payload.data(), c, kCases[c].sender, mask) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

// The record a block must hold when `mask` was sent in case c. 0: as expected. Counts the words that differ from
// what the intended mask gives.
uint32_t expect(uint32_t c, uint32_t block, uint32_t mask, uint32_t w) {
  const uint32_t rank = block % kRanks;
  if (w + 2 >= kRecord) {  // the sender's uint2
    if (rank != kCases[c].sender) return 0;
    return w + 2 == kRecord ? (rank << 24) + 0x400u + kSlot * 4 : mask;
  }
  const uint32_t word = w + kFirstData;
  if ((mask >> rank) & 1u && word >= kSlot && word < kSlot + kPayload) return payload_word(c, word - kSlot);
  return guard(c, rank, word);
}

}  // namespace

// --capture prints each block's record; --wrong-mask sends the folded masks.
int main(int argc, char** argv) {
  bool wrong = false, capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!wrong && std::strcmp(argv[i], "--wrong-mask") == 0) wrong = true;
    else return 2;
  }
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  uint32_t differ = 0, words = 0;
  for (uint32_t c = 0; c < kCaseCount; ++c) {
    const uint32_t mask = wrong ? (kCases[c].mask & 0xFFu) | ((kCases[c].mask >> 4) & 0xF0u) : kCases[c].mask;
    const std::vector<uint32_t> out = run(c, mask);
    for (uint32_t block = 0; block < 2 * kRanks; ++block) {
      const uint32_t* record = out.data() + block * kRecord;
      if (capture) {
        std::printf("BLOCK %s %s %u", wrong ? "wrong-mask" : "boundary", kCases[c].name, block);
        for (uint32_t w = 0; w < kRecord; ++w) std::printf(" %08x", record[w]);
        std::putchar('\n');
      }
      for (uint32_t w = 0; w < kRecord; ++w) {
        ++words;
        if (record[w] != expect(c, block, mask, w)) {
          std::fprintf(stderr, "ERROR case %s block %u word %u is %08x, not %08x\n", kCases[c].name, block, w, record[w],
                       expect(c, block, mask, w));
          return 2;
        }
        differ += record[w] != expect(c, block, kCases[c].mask, w);
      }
    }
  }
  if (wrong) {
    std::fprintf(stderr, "FAIL: %u of %u words differ from the intended masks\n", differ, words);
    return differ ? 1 : 2;
  }
  std::printf("cluster_multicast_12block: 4 masks with ranks 8 to 11, 2 clusters of 12, %u words as intended\n", words);
  return 0;
}
