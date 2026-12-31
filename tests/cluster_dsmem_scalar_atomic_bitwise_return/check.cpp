// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_AND_U32
#define CUDA_EMU_ATOMIC_OR_U32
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
enum class Operation { bit_and, bit_or };

constexpr unsigned allocation_bytes = slots * sizeof(uint32_t);
alignas(128) thread_local uint32_t backing[2048];

struct Record {
  uint32_t local[slots];
  uint32_t old_value;
  bool mapping_ok;
};

uint32_t pattern(unsigned block, unsigned slot) {
  return 0x810000f0u | (block << 12) | slot;
}

uint32_t caller_bit(Operation operation, unsigned caller) {
  const unsigned base = operation == Operation::bit_and ? 4 : 8;
  return uint32_t{1} << (base + caller % cluster_blocks);
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void atomic_kernel(Record* records, Operation operation, bool wrong_peer) {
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
      if (record.mapping_ok) {
        const uint32_t bit = caller_bit(operation, block);
        record.old_value = operation == Operation::bit_and ? atomicAnd(target, ~bit)
                                                           : atomicOr(target, bit);
      }
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) records[block].local[slot] = words[slot];
  }
}

int check(Operation operation, bool wrong_peer, bool capture) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), allocation_bytes, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, atomic_kernel, records.data(), operation, wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  unsigned old_mismatches = 0;
  unsigned final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s-%s %u %u", operation == Operation::bit_and ? "and" : "or",
                  wrong_peer ? "wrong-peer" : "normal",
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
      // The selected bit always changes: AND clears a seeded bit and OR sets a clear bit.
      const uint32_t expected = seed ^ caller_bit(operation, caller);
      if (record.local[target_slot] != expected) {
        std::fprintf(stderr, "ERROR block %u: final atomic word differs\n", block);
        return 2;
      }
      final_mismatches += record.local[target_slot] != (seed ^ caller_bit(operation, intended_caller));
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
  std::puts("cluster_dsmem_scalar_atomic_bitwise_return: 4 old values, 4 final words, 20 unchanged words");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const bool capture = argc > 1 && std::strcmp(argv[1], "--capture") == 0;
  if (capture) {
    --argc;
    ++argv;
  }
  if (argc > 3) return 2;
  Operation operation = Operation::bit_and;
  if (argc >= 2 && std::strcmp(argv[1], "or") == 0) operation = Operation::bit_or;
  else if (argc >= 2 && std::strcmp(argv[1], "and") != 0) return 2;
  if (argc == 3 && std::strcmp(argv[2], "--wrong-peer") != 0) return 2;
  return check(operation, argc == 3, capture);
}
