// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned slots = 3;
constexpr unsigned cluster_blocks = 4;
constexpr unsigned grid_blocks = 8;
constexpr unsigned target_slot = 1;

constexpr unsigned allocation_bytes = slots * sizeof(uint32_t);
alignas(128) thread_local uint32_t backing[2048];

struct Record {
  uint32_t local[slots];
  uint32_t old_value;
  bool mapping_ok;
};

uint32_t pattern(unsigned block, unsigned slot) {
  return 0x81000000u | (block << 12) | slot;
}

uint32_t increment(unsigned caller) {
  return 0x100u + caller;
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void atomic_kernel(Record* records, bool wrong_peer) {
  auto* words = backing;
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) words[slot] = pattern(block, slot);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[block];
    record.mapping_ok = true;
    // Ranks 0 and 1 map to distinct remote ranks 2 and 3. The control swaps them.
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      auto* target = static_cast<uint32_t*>(__cluster_map_shared_rank(&words[target_slot], peer));
      record.mapping_ok = __isClusterShared(target) && !__isCtaShared(target) &&
                          __cluster_query_shared_rank(target) == peer;
      if (record.mapping_ok) record.old_value = atomicAdd(target, increment(block));
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) records[block].local[slot] = words[slot];
  }
}

int check(bool wrong_peer, bool capture) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), allocation_bytes, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, atomic_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  unsigned old_mismatches = 0;
  unsigned final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", wrong_peer ? "wrong-peer" : "boundary",
                  block, static_cast<unsigned>(record.mapping_ok));
      std::printf(" %08x", record.old_value);
      for (const auto word : record.local) std::printf(" %08x", word);
      std::putchar('\n');
    }
    if (!record.mapping_ok) {
      std::fprintf(stderr, "ERROR block %u: peer mapping failed\n", block);
      return 2;
    }
    const unsigned rank = block % cluster_blocks;
    const unsigned cluster_base = block - rank;
    const bool receiver = rank >= 2;
    for (unsigned slot = 0; slot < slots; ++slot) {
      if ((!receiver || slot != target_slot) && record.local[slot] != pattern(block, slot)) {
        std::fprintf(stderr, "ERROR block %u: local word %u changed\n", block, slot);
        return 2;
      }
    }
    if (receiver) {
      const unsigned intended_caller = cluster_base + rank - 2;
      const unsigned caller = intended_caller ^ unsigned(wrong_peer);
      const uint32_t seed = pattern(block, target_slot);
      if (record.local[target_slot] != seed + increment(caller)) {
        std::fprintf(stderr, "ERROR block %u: final atomic word differs\n", block);
        return 2;
      }
      final_mismatches += record.local[target_slot] != seed + increment(intended_caller);
    } else {
      const unsigned intended_peer = cluster_base + rank + 2;
      const unsigned peer = intended_peer ^ unsigned(wrong_peer);
      if (record.old_value != pattern(peer, target_slot)) {
        std::fprintf(stderr, "ERROR block %u: returned atomic word differs\n", block);
        return 2;
      }
      old_mismatches += record.old_value != pattern(intended_peer, target_slot);
    }
  }
  if (old_mismatches || final_mismatches) {
    std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", old_mismatches, final_mismatches);
    return 1;
  }
  std::puts("cluster_dsmem_rank_remap_scalar_atomic_return: 4 old values, 4 final words, 20 unchanged words");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_peer = false;
  bool capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (!wrong_peer && std::strcmp(argv[i], "--wrong-peer") == 0) {
      wrong_peer = true;
    } else {
      return 2;
    }
  }
  return check(wrong_peer, capture);
}
