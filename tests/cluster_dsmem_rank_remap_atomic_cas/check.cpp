// SPDX-License-Identifier: Apache-2.0
// atomicCAS on another block's shared memory through __cluster_map_shared_rank, on 32-bit and 64-bit words.
// In each cluster, rank 0 swaps with the peer's exact seed and succeeds; rank 1 compares with a seed that has one
// bit flipped and fails, so the peer's word stays. The 64-bit failure flips a bit of the high half only, so a path
// that compares 32 bits would swap.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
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
constexpr unsigned wide_offset = 16;  // bytes: the 64-bit words follow the 32-bit ones, 8-byte aligned

constexpr unsigned allocation_bytes = wide_offset + slots * sizeof(unsigned long long);
alignas(128) thread_local unsigned long long backing[1024];

struct Record {
  unsigned narrow[slots];
  unsigned long long wide[slots];
  unsigned old_narrow;
  unsigned long long old_wide;
  bool mapping_ok;
};

unsigned narrow_seed(unsigned block, unsigned slot) {
  return 0x81000000u | (block << 12) | (slot << 4) | 0x3u;
}

unsigned long long wide_seed(unsigned block, unsigned slot) {
  return (static_cast<unsigned long long>(0x92000000u | (block << 12) | slot) << 32) | (0x00A50000u | (block << 8) | slot);
}

unsigned narrow_swap(unsigned caller) { return 0xC0DE0000u | (caller << 4) | 0x5u; }

unsigned long long wide_swap(unsigned caller) {
  return (static_cast<unsigned long long>(0xC0DE0000u | caller) << 32) | (0x5A5A0000u | caller);
}

// The compare that rank 0 (succeeds) or rank 1 (fails) passes for a peer.
unsigned narrow_compare(unsigned rank, unsigned peer) { return narrow_seed(peer, target_slot) ^ (rank ? 0x80000000u : 0u); }

unsigned long long wide_compare(unsigned rank, unsigned peer) {
  return wide_seed(peer, target_slot) ^ (rank ? 1ull << 40 : 0ull);
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void cas_kernel(Record* records, bool wrong_peer) {
  auto* narrow = reinterpret_cast<unsigned*>(backing);
  auto* wide = reinterpret_cast<unsigned long long*>(reinterpret_cast<unsigned char*>(backing) + wide_offset);
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) {
      narrow[slot] = narrow_seed(block, slot);
      wide[slot] = wide_seed(block, slot);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[block];
    record.mapping_ok = true;
    // Ranks 0 and 1 swap on ranks 2 and 3. The control swaps the two peers.
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      const unsigned peer_block = block - rank + peer;
      auto* narrow_target = static_cast<unsigned*>(__cluster_map_shared_rank(&narrow[target_slot], peer));
      auto* wide_target = static_cast<unsigned long long*>(__cluster_map_shared_rank(&wide[target_slot], peer));
      record.mapping_ok = __isClusterShared(narrow_target) && !__isCtaShared(narrow_target) &&
                          __cluster_query_shared_rank(narrow_target) == peer && __isClusterShared(wide_target) &&
                          !__isCtaShared(wide_target) && __cluster_query_shared_rank(wide_target) == peer;
      if (record.mapping_ok) {
        record.old_narrow = atomicCAS(narrow_target, narrow_compare(rank, peer_block), narrow_swap(block));
        record.old_wide = atomicCAS(wide_target, wide_compare(rank, peer_block), wide_swap(block));
      }
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) {
      records[block].narrow[slot] = narrow[slot];
      records[block].wide[slot] = wide[slot];
    }
  }
}

// 0: every word as intended. 1: words differ from the intended mapping, but each is exactly what the
// launched mapping gives. 2: any other result. Mismatches count old values and final words, of both widths.
int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), allocation_bytes, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, cas_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u %08x %016llx", wrong_peer ? "wrong-peer" : "boundary", block,
                  static_cast<unsigned>(record.mapping_ok), record.old_narrow, record.old_wide);
      for (const auto word : record.narrow) std::printf(" %08x", word);
      for (const auto word : record.wide) std::printf(" %016llx", word);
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
      if (receiver && slot == target_slot) continue;
      if (record.narrow[slot] != narrow_seed(block, slot) || record.wide[slot] != wide_seed(block, slot)) {
        std::fprintf(stderr, "ERROR block %u: local word %u changed\n", block, slot);
        return 2;
      }
    }
    if (receiver) {
      // The launched caller of this block, and whether its compare matched; then the same for the intended one.
      const unsigned caller_rank = (rank - 2) ^ unsigned(wrong_peer);
      const unsigned intended_rank = rank - 2;
      const auto final_narrow = [&](unsigned r) { return r == 0 ? narrow_swap(cluster_base) : narrow_seed(block, target_slot); };
      const auto final_wide = [&](unsigned r) { return r == 0 ? wide_swap(cluster_base) : wide_seed(block, target_slot); };
      if (record.narrow[target_slot] != final_narrow(caller_rank) || record.wide[target_slot] != final_wide(caller_rank)) {
        std::fprintf(stderr, "ERROR block %u: final words %08x %016llx, not %08x %016llx\n", block,
                     record.narrow[target_slot], record.wide[target_slot], final_narrow(caller_rank), final_wide(caller_rank));
        return 2;
      }
      final_mismatches += (record.narrow[target_slot] != final_narrow(intended_rank)) +
                          (record.wide[target_slot] != final_wide(intended_rank));
    } else {
      // A CAS returns the word it found, whether it swapped or not.
      const unsigned peer = cluster_base + (rank ^ (wrong_peer ? 3u : 2u));
      const unsigned intended_peer = cluster_base + rank + 2;
      if (record.old_narrow != narrow_seed(peer, target_slot) || record.old_wide != wide_seed(peer, target_slot)) {
        std::fprintf(stderr, "ERROR block %u: returned words %08x %016llx differ\n", block, record.old_narrow,
                     record.old_wide);
        return 2;
      }
      old_mismatches += (record.old_narrow != narrow_seed(intended_peer, target_slot)) +
                        (record.old_wide != wide_seed(intended_peer, target_slot));
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

constexpr const char* summary =
    "cluster_dsmem_rank_remap_atomic_cas: 8 old values, 4 swapped and 4 kept final words, 40 unchanged words";

}  // namespace

// --capture prints each block record.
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
  if (check(true, false, old_mismatches, final_mismatches) != 1 || old_mismatches != 8 || final_mismatches != 8) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 8 and 8\n",
                 old_mismatches, final_mismatches);
    return 1;
  }
  std::printf("%s; wrong-peer control rejected 8 old values and 8 final words\n", summary);
  return 0;
}
