// SPDX-License-Identifier: Apache-2.0
// atomicExch on another block's shared memory through __cluster_map_shared_rank, on unsigned int, float and
// unsigned long long words. Ranks 0 and 1 of each cluster exchange word 1 of ranks 2 and 3 and must get the
// peer's seed back. The float seeds and values are NaNs with payloads and a negative zero, which an exchange
// passes on bit for bit; the 64-bit values differ from the seeds in both halves.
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
constexpr unsigned real_offset = 16;  // bytes
constexpr unsigned wide_offset = 32;  // bytes, 8-byte aligned

constexpr unsigned allocation_bytes = wide_offset + slots * sizeof(unsigned long long);
alignas(128) thread_local unsigned long long backing[1024];

struct Record {
  unsigned narrow[slots];
  unsigned real[slots];  // float bits
  unsigned long long wide[slots];
  unsigned old_narrow;
  unsigned old_real;
  unsigned long long old_wide;
  bool mapping_ok;
};

unsigned narrow_seed(unsigned block, unsigned slot) { return 0x81000000u | (block << 12) | (slot << 4) | 0x3u; }

// Quiet NaNs with a payload, of both signs; slot 2 of odd blocks is -0.0.
unsigned real_seed(unsigned block, unsigned slot) {
  if (slot == 2 && (block & 1)) return 0x80000000u;
  return ((block & 2) ? 0xFFC00000u : 0x7FC00000u) | (block << 8) | slot;
}

unsigned long long wide_seed(unsigned block, unsigned slot) {
  return (static_cast<unsigned long long>(0x92000000u | (block << 12) | slot) << 32) | (0x00A50000u | (block << 8) | slot);
}

unsigned narrow_swap(unsigned caller) { return 0xC0DE0000u | (caller << 4) | 0x5u; }

// Signalling NaN payloads: an exchange must not make them quiet.
unsigned real_swap(unsigned caller) { return ((caller & 1) ? 0xFF800000u : 0x7F800000u) | 0x00200000u | (caller << 4) | 0x9u; }

unsigned long long wide_swap(unsigned caller) {
  return (static_cast<unsigned long long>(0xC0DE0000u | caller) << 32) | (0x5A5A0000u | caller);
}

float as_float(unsigned bits) {
  float value;
  std::memcpy(&value, &bits, sizeof value);
  return value;
}

unsigned as_bits(float value) {
  unsigned bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void exch_kernel(Record* records, bool wrong_peer) {
  auto* bytes = reinterpret_cast<unsigned char*>(backing);
  auto* narrow = reinterpret_cast<unsigned*>(bytes);
  auto* real = reinterpret_cast<float*>(bytes + real_offset);
  auto* wide = reinterpret_cast<unsigned long long*>(bytes + wide_offset);
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) {
      narrow[slot] = narrow_seed(block, slot);
      real[slot] = as_float(real_seed(block, slot));
      wide[slot] = wide_seed(block, slot);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[block];
    record.mapping_ok = true;
    // Ranks 0 and 1 exchange on ranks 2 and 3. The control swaps the two peers.
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      auto* narrow_target = static_cast<unsigned*>(__cluster_map_shared_rank(&narrow[target_slot], peer));
      auto* real_target = static_cast<float*>(__cluster_map_shared_rank(&real[target_slot], peer));
      auto* wide_target = static_cast<unsigned long long*>(__cluster_map_shared_rank(&wide[target_slot], peer));
      record.mapping_ok = true;
      for (const void* target : {static_cast<const void*>(narrow_target), static_cast<const void*>(real_target),
                                 static_cast<const void*>(wide_target)}) {
        record.mapping_ok = record.mapping_ok && __isClusterShared(target) && !__isCtaShared(target) &&
                            __cluster_query_shared_rank(target) == peer;
      }
      if (record.mapping_ok) {
        record.old_narrow = atomicExch(narrow_target, narrow_swap(block));
        record.old_real = as_bits(atomicExch(real_target, as_float(real_swap(block))));
        record.old_wide = atomicExch(wide_target, wide_swap(block));
      }
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) {
      records[block].narrow[slot] = narrow[slot];
      records[block].real[slot] = as_bits(real[slot]);
      records[block].wide[slot] = wide[slot];
    }
  }
}

// 0: every word as intended. 1: words differ from the intended mapping, but each is exactly what the
// launched mapping gives. 2: any other result. Mismatches count old values and final words of the three types.
int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), allocation_bytes, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, exch_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u %08x %08x %016llx", wrong_peer ? "wrong-peer" : "boundary", block,
                  static_cast<unsigned>(record.mapping_ok), record.old_narrow, record.old_real, record.old_wide);
      for (const auto word : record.narrow) std::printf(" %08x", word);
      for (const auto word : record.real) std::printf(" %08x", word);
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
      if (record.narrow[slot] != narrow_seed(block, slot) || record.real[slot] != real_seed(block, slot) ||
          record.wide[slot] != wide_seed(block, slot)) {
        std::fprintf(stderr, "ERROR block %u: local word %u changed\n", block, slot);
        return 2;
      }
    }
    if (receiver) {
      const unsigned caller = cluster_base + ((rank - 2) ^ unsigned(wrong_peer));
      const unsigned intended = cluster_base + rank - 2;
      if (record.narrow[target_slot] != narrow_swap(caller) || record.real[target_slot] != real_swap(caller) ||
          record.wide[target_slot] != wide_swap(caller)) {
        std::fprintf(stderr, "ERROR block %u: final words %08x %08x %016llx, not %08x %08x %016llx\n", block,
                     record.narrow[target_slot], record.real[target_slot], record.wide[target_slot], narrow_swap(caller),
                     real_swap(caller), wide_swap(caller));
        return 2;
      }
      final_mismatches += (record.narrow[target_slot] != narrow_swap(intended)) +
                          (record.real[target_slot] != real_swap(intended)) +
                          (record.wide[target_slot] != wide_swap(intended));
    } else {
      const unsigned peer = cluster_base + (rank ^ (wrong_peer ? 3u : 2u));
      const unsigned intended = cluster_base + rank + 2;
      if (record.old_narrow != narrow_seed(peer, target_slot) || record.old_real != real_seed(peer, target_slot) ||
          record.old_wide != wide_seed(peer, target_slot)) {
        std::fprintf(stderr, "ERROR block %u: returned words %08x %08x %016llx differ\n", block, record.old_narrow,
                     record.old_real, record.old_wide);
        return 2;
      }
      old_mismatches += (record.old_narrow != narrow_seed(intended, target_slot)) +
                        (record.old_real != real_seed(intended, target_slot)) +
                        (record.old_wide != wide_seed(intended, target_slot));
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

constexpr const char* summary =
    "cluster_dsmem_rank_remap_atomic_exch: 12 old values, 12 exchanged final words, 60 unchanged words";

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
  if (check(true, false, old_mismatches, final_mismatches) != 1 || old_mismatches != 12 || final_mismatches != 12) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 12 and 12\n",
                 old_mismatches, final_mismatches);
    return 1;
  }
  std::printf("%s; wrong-peer control rejected 12 old values and 12 final words\n", summary);
  return 0;
}
