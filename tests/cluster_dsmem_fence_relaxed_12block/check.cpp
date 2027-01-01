// SPDX-License-Identifier: Apache-2.0
// The documented order for a relaxed cluster barrier in a 12-block cluster: each thread stores into another block's
// shared memory through __cluster_map_shared_rank, then __threadfence_cluster(), then
// __cluster_barrier_arrive_relaxed() and __cluster_barrier_wait(), and only then reads what was stored into its own
// block. Two clusters of 12 blocks of 64 threads; rank r stores into rank (r + 5) mod 12, so each block receives
// from rank (r + 7) mod 12. Each block records its 64 words and 2 guards.
//
// The control (--no-fence) leaves the fence out. A relaxed arrival does not order the stores before it, so the
// emulator's race check must stop the launch with a data race in shared memory. That mode runs on the emulator only.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "shared_races.h"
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

constexpr unsigned kRanks = 12;
constexpr unsigned kBlocks = 2 * kRanks;
constexpr unsigned kThreads = 64;
constexpr unsigned kWords = kThreads + 2;  // word 0 and word 65 are guards
constexpr unsigned kShift = 5;

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ uint32_t seed(unsigned block, unsigned word) { return 0x5EED0000u | (block << 8) | word; }
__host__ __device__ uint32_t value(unsigned sender_block, unsigned thread) { return 0xF0000000u | (sender_block << 16) | (thread * 0x101u); }

KERNEL void fence_kernel(uint32_t* out, bool fence) {
  const unsigned block = blockIdx.x, t = threadIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  smem[1 + t] = seed(block, 1 + t);
  if (t == 0) smem[0] = seed(block, 0), smem[kWords - 1] = seed(block, kWords - 1);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  auto* to = static_cast<uint32_t*>(__cluster_map_shared_rank(smem, (rank + kShift) % kRanks));
  to[1 + (t + 3) % kThreads] = value(block, t);
  if (fence) __threadfence_cluster();
  __cluster_barrier_arrive_relaxed();
  __cluster_barrier_wait();

  out[block * kWords + 1 + t] = smem[1 + t];
  if (t == 0) out[block * kWords] = smem[0], out[block * kWords + kWords - 1] = smem[kWords - 1];
  __cluster_barrier_arrive();  // no block leaves while another may still store into it
  __cluster_barrier_wait();
}

#ifdef __CUDACC__
void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}
#endif

std::vector<uint32_t> run(bool fence) {
  std::vector<uint32_t> out(kBlocks * kWords, 0);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kRanks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(kThreads), kWords * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t* d = nullptr;
  require(cudaMalloc(&d, out.size() * 4), "allocate");
  require(cudaMemset(d, 0, out.size() * 4), "clear");
  require(cudaFuncSetAttribute(fence_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "allow 12-block clusters");
  require(cudaLaunchKernelEx(&cfg, fence_kernel, d, fence), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kRanks, region);
  emu::non_portable_clusters(fence_kernel, true);  // what cudaFuncSetAttribute(..., cudaFuncAttributeNonPortableClusterSizeAllowed, 1) sets
  if (cudaLaunchKernelEx(&cfg, fence_kernel, out.data(), fence) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
  if (!emu::shared_accesses_checked()) {
    std::fputs("ERROR the race check checked nothing\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

}  // namespace

// --capture prints each block's words; --no-fence (emulator only) leaves the fence out.
int main(int argc, char** argv) {
  bool capture = false, no_fence = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!no_fence && std::strcmp(argv[i], "--no-fence") == 0) no_fence = true;
    else return 2;
  }
#ifdef __CUDACC__
  if (no_fence) return 2;
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  const std::vector<uint32_t> out = run(!no_fence);
  unsigned received = 0;
  for (unsigned block = 0; block < kBlocks; ++block) {
    const uint32_t* w = out.data() + block * kWords;
    if (capture) {
      std::printf("BLOCK %u", block);
      for (unsigned i = 0; i < kWords; ++i) std::printf(" %08x", w[i]);
      std::putchar('\n');
    }
    const unsigned rank = block % kRanks, sender = block - rank + (rank + kRanks - kShift) % kRanks;
    for (unsigned i = 0; i < kWords; ++i) {
      uint32_t want = seed(block, i);
      if (i >= 1 && i <= kThreads) want = value(sender, (i - 1 + kThreads - 3) % kThreads);
      if (w[i] != want) {
        std::fprintf(stderr, "ERROR block %u word %u is %08x, not %08x\n", block, i, w[i], want);
        return 1;
      }
      received += i >= 1 && i <= kThreads;
    }
  }
  std::printf("cluster_dsmem_fence_relaxed_12block: %u words stored into other blocks before a relaxed arrival behind "
              "__threadfence_cluster, 48 guards, 2 clusters of 12\n", received);
  return 0;
}
