// SPDX-License-Identifier: Apache-2.0
// 64-bit atomicAdd on another block's shared memory through __cluster_map_shared_rank.
// Every seed and increment carries out of the low 32 bits, so a path that splits or
// truncates the 64-bit word gives another final word and another high half.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U64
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

constexpr unsigned allocation_bytes = slots * sizeof(unsigned long long);
alignas(128) thread_local unsigned long long backing[1024];

struct Record {
  unsigned long long local[slots];
  unsigned long long old_value;
  bool mapping_ok;
};

unsigned long long pattern(unsigned block, unsigned slot) {
  return (static_cast<unsigned long long>(0x81000000u | (block << 12) | slot) << 32) | (0xFFFFFF80u | slot);
}

unsigned long long increment(unsigned caller) {
  return 0x0000000300000090ull + (static_cast<unsigned long long>(caller) << 40) + caller;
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
    // Ranks 0 and 1 add into ranks 2 and 3. The control swaps the two peers.
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      auto* target = static_cast<unsigned long long*>(__cluster_map_shared_rank(&words[target_slot], peer));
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

// 0: every word as intended. 1: words differ from the intended mapping, but each is
// exactly what the launched mapping gives. 2: any other result.
int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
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

  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u %016llx", wrong_peer ? "wrong-peer" : "boundary", block,
                  static_cast<unsigned>(record.mapping_ok), record.old_value);
      for (const auto word : record.local) std::printf(" %016llx", word);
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
      const unsigned long long seed = pattern(block, target_slot);
      const unsigned long long want = seed + increment(caller);
      // The low halves always carry: a 32-bit split would leave the high half one short.
      if (static_cast<uint32_t>(seed) + static_cast<uint32_t>(increment(caller)) >= static_cast<uint32_t>(seed)) {
        std::fprintf(stderr, "ERROR block %u: the seed does not carry\n", block);
        return 2;
      }
      if (record.local[target_slot] != want) {
        std::fprintf(stderr, "ERROR block %u: final atomic word %016llx, not %016llx\n", block,
                     record.local[target_slot], want);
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
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

constexpr const char* summary =
    "cluster_dsmem_rank_remap_u64_atomic_add: 4 old values, 4 carried final words, 20 unchanged words";

}  // namespace

// --capture prints each block record in the format of the GB10 capture in gb10-2263.txt.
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
  unsigned old_mismatches = 0, final_mismatches = 0;
  if (wrong_peer) {
    const int status = check(true, capture, old_mismatches, final_mismatches);
    if (status == 1) std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", old_mismatches, final_mismatches);
    return status;
  }
  if (check(false, capture, old_mismatches, final_mismatches) != 0) {
    std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", old_mismatches, final_mismatches);
    return 1;
  }
  // The wrong-peer control runs in the same test and must miss every intended word.
  if (check(true, false, old_mismatches, final_mismatches) != 1 || old_mismatches != 4 || final_mismatches != 4) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 4 and 4\n",
                 old_mismatches, final_mismatches);
    return 1;
  }
  std::printf("%s; wrong-peer control rejected 4 old values and 4 final words\n", summary);
  return 0;
}
