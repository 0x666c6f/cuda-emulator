// SPDX-License-Identifier: Apache-2.0
// atomicSub on unsigned int and int, and atomicAdd on int, on another block's shared memory through
// __cluster_map_shared_rank, at the points where the 32-bit word wraps: 0 - n, INT_MIN - n, INT_MAX + n, and a
// negative operand. Ranks 0 and 1 of each 4-block cluster work on words 0..3 of ranks 2 and 3; word 4 is a guard.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kCases = 4;
constexpr unsigned kSlots = kCases + 1;
constexpr unsigned kClusterBlocks = 4;
constexpr unsigned kGridBlocks = 8;

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

struct Record {
  uint32_t local[kSlots];
  uint32_t old_value[kCases];
  uint32_t mapping_ok;
};

__host__ __device__ uint32_t seed(unsigned block, unsigned slot) {
  switch (slot) {
    case 0: return block;                                 // unsigned: 0 - n wraps to the top
    case 1: return uint32_t(INT_MIN) + block;              // int: INT_MIN + b - n wraps to the top
    case 2: return uint32_t(INT_MAX) - block;              // int: INT_MAX - b + n wraps to the bottom
    case 3: return uint32_t(-5 - int(block));              // int: minus a negative number adds
    default: return 0xA5A50000u | (block << 8);
  }
}

__host__ __device__ uint32_t operand(unsigned slot, unsigned caller) {
  switch (slot) {
    case 0: return 9u + caller;
    case 1: return 3u + caller;
    case 2: return 5u + caller;
    default: return uint32_t(-7 - int(caller));
  }
}

// atomicSub for words 0, 1 and 3, atomicAdd for word 2; in 32 bits, as the hardware wraps.
uint32_t after(unsigned slot, uint32_t old, uint32_t value) { return slot == 2 ? old + value : old - value; }

KERNEL void subadd_kernel(Record* records, bool wrong_peer) {
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    for (unsigned s = 0; s < kSlots; ++s) smem[s] = seed(block, s);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    Record& record = records[block];
    record.mapping_ok = 1;
    if (rank < 2) {  // ranks 0 and 1 work on ranks 2 and 3; the control swaps the two peers
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      auto* words = static_cast<uint32_t*>(__cluster_map_shared_rank(smem, peer));
      record.mapping_ok = __isClusterShared(words) && !__isCtaShared(words) && __cluster_query_shared_rank(words) == peer;
      if (record.mapping_ok) {
        record.old_value[0] = atomicSub(words, operand(0, block));
        record.old_value[1] = uint32_t(atomicSub(reinterpret_cast<int*>(words + 1), int(operand(1, block))));
        record.old_value[2] = uint32_t(atomicAdd(reinterpret_cast<int*>(words + 2), int(operand(2, block))));
        record.old_value[3] = uint32_t(atomicSub(reinterpret_cast<int*>(words + 3), int(operand(3, block))));
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned s = 0; s < kSlots; ++s) records[block].local[s] = smem[s];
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

std::vector<Record> run(bool wrong_peer) {
  std::vector<Record> records(kGridBlocks);
  std::memset(records.data(), 0, records.size() * sizeof(Record));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kClusterBlocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kGridBlocks), dim3(32), kSlots * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  Record* d = nullptr;
  const size_t n = records.size() * sizeof(Record);
  require(cudaMalloc(&d, n), "allocate");
  require(cudaMemset(d, 0, n), "clear");
  require(cudaLaunchKernelEx(&cfg, subadd_kernel, d, wrong_peer), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(records.data(), d, n, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kClusterBlocks, region);
  if (cudaLaunchKernelEx(&cfg, subadd_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return records;
}

int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
  const std::vector<Record> records = run(wrong_peer);
  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < kGridBlocks; ++block) {
    const Record& r = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", wrong_peer ? "wrong-peer" : "boundary", block, r.mapping_ok);
      for (const auto w : r.old_value) std::printf(" %08x", w);
      for (const auto w : r.local) std::printf(" %08x", w);
      std::putchar('\n');
    }
    if (!r.mapping_ok) {
      std::fprintf(stderr, "ERROR block %u: peer mapping failed\n", block);
      return 2;
    }
    const unsigned rank = block % kClusterBlocks, base = block - rank;
    const bool receiver = rank >= 2;
    for (unsigned s = 0; s < kSlots; ++s) {
      if (receiver && s < kCases) continue;
      if (r.local[s] != seed(block, s)) {
        std::fprintf(stderr, "ERROR block %u: local word %u changed\n", block, s);
        return 2;
      }
    }
    for (unsigned s = 0; s < kCases; ++s) {
      if (receiver) {
        const unsigned caller = base + ((rank - 2) ^ unsigned(wrong_peer)), intended = base + rank - 2;
        const uint32_t want = after(s, seed(block, s), operand(s, caller));
        if (r.local[s] != want) {
          std::fprintf(stderr, "ERROR block %u: word %u is %08x, not %08x\n", block, s, r.local[s], want);
          return 2;
        }
        final_mismatches += want != after(s, seed(block, s), operand(s, intended));
      } else {
        const unsigned peer = base + (rank ^ (wrong_peer ? 3u : 2u)), intended = base + rank + 2;
        if (r.old_value[s] != seed(peer, s)) {
          std::fprintf(stderr, "ERROR block %u: returned word %u is %08x\n", block, s, r.old_value[s]);
          return 2;
        }
        old_mismatches += r.old_value[s] != seed(intended, s);
      }
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

}  // namespace

// --capture prints each block record.
int main(int argc, char** argv) {
  bool wrong_peer = false, capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!wrong_peer && std::strcmp(argv[i], "--wrong-peer") == 0) wrong_peer = true;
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
  unsigned olds = 0, finals = 0;
  if (wrong_peer) {
    const int status = check(true, capture, olds, finals);
    if (status == 1) std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", olds, finals);
    return status;
  }
  if (check(false, capture, olds, finals) != 0) {
    std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", olds, finals);
    return 1;
  }
  // Every seed and every operand differs by block, so all 16 old values and all 16 final words must move.
  if (check(true, false, olds, finals) != 1 || olds != 16 || finals != 16) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 16 and 16\n", olds, finals);
    return 1;
  }
  std::printf("cluster_dsmem_rank_remap_atomic_subadd: 16 old values, 16 wrapped or signed final words, 24 unchanged words; "
              "wrong-peer control rejected 16 old values and 16 final words\n");
  return 0;
}
