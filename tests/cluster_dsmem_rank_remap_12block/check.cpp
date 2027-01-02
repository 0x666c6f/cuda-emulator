// SPDX-License-Identifier: Apache-2.0
// Loads and stores on other blocks' shared memory through __cluster_map_shared_rank in a 12-block cluster, the
// non-portable size that a GB10 runs once the kernel allows it. Two clusters of 12 blocks each:
//   - rank r stores its tag into word r of the inbox of rank (5r + 7) mod 12, a permutation of the 12 ranks, so
//     each block receives exactly one tag, in the word of its sender;
//   - rank r loads the seed of word 0 (a guard) of rank (7r + 3) mod 12.
// The control maps to (5r + 8) and (7r + 4) mod 12 instead: every load and every received tag must then move.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned cluster_blocks = 12;
constexpr unsigned grid_blocks = 24;
constexpr unsigned slots = cluster_blocks + 2;  // word 0 and word 13 are guards, words 1..12 the inbox

constexpr unsigned allocation_bytes = slots * sizeof(unsigned);
alignas(128) thread_local unsigned backing[2048];

struct Record {
  unsigned local[slots];
  unsigned loaded;
  unsigned cluster_size;
  bool mapping_ok;
};

__host__ __device__ unsigned seed(unsigned block, unsigned slot) { return 0x5EED0000u | (block << 8) | slot; }
__host__ __device__ unsigned tag(unsigned block) { return 0xD5000000u | (block << 12) | 0xA5u; }
__host__ __device__ unsigned store_peer(unsigned rank, bool wrong) { return (5 * rank + (wrong ? 8 : 7)) % cluster_blocks; }
__host__ __device__ unsigned load_peer(unsigned rank, bool wrong) { return (7 * rank + (wrong ? 4 : 3)) % cluster_blocks; }

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void remap_kernel(Record* records, bool wrong_peer) {
  auto* words = backing;
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) words[slot] = seed(block, slot);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[block];
    record.cluster_size = __clusterSizeInBlocks();
    const unsigned to = store_peer(rank, wrong_peer);
    const unsigned from = load_peer(rank, wrong_peer);
    auto* inbox = static_cast<unsigned*>(__cluster_map_shared_rank(&words[1 + rank], to));
    auto* guard = static_cast<unsigned*>(__cluster_map_shared_rank(&words[0], from));
    record.mapping_ok = __isClusterShared(inbox) && __cluster_query_shared_rank(inbox) == to &&
                        __isClusterShared(guard) && __cluster_query_shared_rank(guard) == from &&
                        (to == rank) == static_cast<bool>(__isCtaShared(inbox)) &&
                        (from == rank) == static_cast<bool>(__isCtaShared(guard));
    if (record.mapping_ok) {
      record.loaded = *guard;
      *inbox = tag(block);
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) records[block].local[slot] = words[slot];
  }
}

// The block of rank `sender` that sends to the block `block` under one mapping, or grid_blocks if none does.
unsigned sender_of(unsigned block, bool wrong) {
  const unsigned base = block - block % cluster_blocks;
  for (unsigned rank = 0; rank < cluster_blocks; ++rank) {
    if (base + store_peer(rank, wrong) == block) return base + rank;
  }
  return grid_blocks;
}

// 0: every word as intended. 1: words differ from the intended mapping, but each is exactly what the
// launched mapping gives. 2: any other result.
int check(bool wrong_peer, bool capture, unsigned& load_mismatches, unsigned& word_mismatches) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);
  emu::non_portable_clusters(remap_kernel, true);  // what cudaFuncSetAttribute(..., cudaFuncAttributeNonPortableClusterSizeAllowed, 1) sets

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), allocation_bytes, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, remap_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  load_mismatches = word_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u %u %08x", wrong_peer ? "wrong-peer" : "boundary", block,
                  static_cast<unsigned>(record.mapping_ok), record.cluster_size, record.loaded);
      for (const auto word : record.local) std::printf(" %08x", word);
      std::putchar('\n');
    }
    if (!record.mapping_ok || record.cluster_size != cluster_blocks) {
      std::fprintf(stderr, "ERROR block %u: peer mapping or cluster size %u failed\n", block, record.cluster_size);
      return 2;
    }
    const unsigned rank = block % cluster_blocks;
    const unsigned base = block - rank;
    if (record.loaded != seed(base + load_peer(rank, wrong_peer), 0)) {
      std::fprintf(stderr, "ERROR block %u: loaded %08x\n", block, record.loaded);
      return 2;
    }
    load_mismatches += record.loaded != seed(base + load_peer(rank, false), 0);
    const unsigned sender = sender_of(block, wrong_peer);
    const unsigned intended = sender_of(block, false);
    for (unsigned slot = 0; slot < slots; ++slot) {
      const auto expect = [&](unsigned from) {
        return from < grid_blocks && slot == 1 + from % cluster_blocks ? tag(from) : seed(block, slot);
      };
      if (record.local[slot] != expect(sender)) {
        std::fprintf(stderr, "ERROR block %u: word %u is %08x, not %08x\n", block, slot, record.local[slot], expect(sender));
        return 2;
      }
      word_mismatches += record.local[slot] != expect(intended);
    }
  }
  return (load_mismatches || word_mismatches) ? 1 : 0;
}

constexpr const char* summary =
    "cluster_dsmem_rank_remap_12block: 24 blocks in 2 clusters of 12, 24 remote loads, 24 remote stores, "
    "312 unchanged words";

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
  unsigned load_mismatches = 0, word_mismatches = 0;
  if (wrong_peer) {
    const int status = check(true, capture, load_mismatches, word_mismatches);
    if (status == 1) std::fprintf(stderr, "FAIL: %u loads and %u words differ\n", load_mismatches, word_mismatches);
    return status;
  }
  if (check(false, capture, load_mismatches, word_mismatches) != 0) {
    std::fprintf(stderr, "FAIL: %u loads and %u words differ\n", load_mismatches, word_mismatches);
    return 1;
  }
  // The wrong-peer control runs in the same test: every load and every received tag must move.
  if (check(true, false, load_mismatches, word_mismatches) != 1 || load_mismatches != 24 || word_mismatches != 48) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u loads and %u words differ, wanted 24 and 48\n", load_mismatches,
                 word_mismatches);
    return 1;
  }
  std::printf("%s; wrong-peer control rejected 24 loads and 48 words\n", summary);
  return 0;
}
