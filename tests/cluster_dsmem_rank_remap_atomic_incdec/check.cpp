// SPDX-License-Identifier: Apache-2.0
// atomicInc and atomicDec on another block's shared memory through __cluster_map_shared_rank. Ranks 0 and 1 of each
// cluster work on words of ranks 2 and 3, each with limits that it derives from the peer's seeds:
//   word 0, atomicInc: rank 0 passes the seed as limit (wraps to 0), rank 1 seed + 5 (adds 1);
//   word 1, atomicInc: rank 0 passes seed - 3 (old above the limit: wraps to 0), rank 1 seed + 1 (reaches the limit);
//   word 3, atomicDec: rank 0 passes seed - 7 (old above the limit: becomes the limit), rank 1 the seed (subtracts 1);
//   word 4, atomicDec: the seed is 0, which becomes the limit: rank 0 passes 0x7777 + its block, rank 1 0xFFFFFFFF.
// Words 2 and 5 are guards.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned slots = 6;
constexpr unsigned ops = 4;
constexpr unsigned cluster_blocks = 4;
constexpr unsigned grid_blocks = 8;

constexpr unsigned allocation_bytes = slots * sizeof(unsigned);
alignas(128) thread_local unsigned backing[2048];

struct Record {
  unsigned local[slots];
  unsigned old_value[ops];
  bool mapping_ok;
};

// The word that operation `op` works on.
__host__ __device__ unsigned slot_of(unsigned op) { return op < 2 ? op : op + 1; }

__host__ __device__ unsigned seed(unsigned block, unsigned slot) {
  switch (slot) {
    case 0: return 0x1000u + 16 * block;
    case 1: return 0x2000u + 16 * block;
    case 3: return 0x3000u + 16 * block;
    case 4: return 0;
    default: return 0xA5000000u | (block << 8) | slot;  // guards
  }
}

__host__ __device__ unsigned limit(unsigned op, unsigned rank, unsigned peer, unsigned caller) {
  const unsigned s = seed(peer, slot_of(op));
  switch (op) {
    case 0: return rank ? s + 5 : s;
    case 1: return rank ? s + 1 : s - 3;
    case 2: return rank ? s : s - 7;
    default: return rank ? 0xFFFFFFFFu : 0x7777u + caller;
  }
}

// What CUDA defines: atomicInc gives (old >= limit) ? 0 : old + 1, atomicDec ((old == 0) || (old > limit)) ? limit : old - 1.
unsigned after(unsigned op, unsigned old, unsigned bound) {
  if (op < 2) return old >= bound ? 0u : old + 1u;
  return (old == 0 || old > bound) ? bound : old - 1u;
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void incdec_kernel(Record* records, bool wrong_peer) {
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
    record.mapping_ok = true;
    // Ranks 0 and 1 work on ranks 2 and 3. The control swaps the two peers.
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      const unsigned peer_block = block - rank + peer;
      for (unsigned op = 0; op < ops && record.mapping_ok; ++op) {
        auto* target = static_cast<unsigned*>(__cluster_map_shared_rank(&words[slot_of(op)], peer));
        record.mapping_ok = __isClusterShared(target) && !__isCtaShared(target) && __cluster_query_shared_rank(target) == peer;
        if (!record.mapping_ok) break;
        const unsigned bound = limit(op, rank, peer_block, block);
        record.old_value[op] = op < 2 ? atomicInc(target, bound) : atomicDec(target, bound);
      }
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) records[block].local[slot] = words[slot];
  }
}

// 0: every word as intended. 1: words differ from the intended mapping, but each is exactly what the
// launched mapping gives. 2: any other result.
int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), allocation_bytes, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, incdec_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", wrong_peer ? "wrong-peer" : "boundary", block, static_cast<unsigned>(record.mapping_ok));
      for (const auto word : record.old_value) std::printf(" %08x", word);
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
      if (receiver && slot != 2 && slot != 5) continue;
      if (record.local[slot] != seed(block, slot)) {
        std::fprintf(stderr, "ERROR block %u: local word %u changed\n", block, slot);
        return 2;
      }
    }
    if (receiver) {
      const unsigned caller_rank = (rank - 2) ^ unsigned(wrong_peer);
      const unsigned intended_rank = rank - 2;
      for (unsigned op = 0; op < ops; ++op) {
        const unsigned slot = slot_of(op);
        const unsigned want = after(op, seed(block, slot), limit(op, caller_rank, block, cluster_base + caller_rank));
        if (record.local[slot] != want) {
          std::fprintf(stderr, "ERROR block %u: final word %u is %08x, not %08x\n", block, slot, record.local[slot], want);
          return 2;
        }
        final_mismatches +=
            want != after(op, seed(block, slot), limit(op, intended_rank, block, cluster_base + intended_rank));
      }
    } else {
      const unsigned peer = cluster_base + (rank ^ (wrong_peer ? 3u : 2u));
      const unsigned intended = cluster_base + rank + 2;
      for (unsigned op = 0; op < ops; ++op) {
        if (record.old_value[op] != seed(peer, slot_of(op))) {
          std::fprintf(stderr, "ERROR block %u: returned word %u is %08x\n", block, op, record.old_value[op]);
          return 2;
        }
        old_mismatches += record.old_value[op] != seed(intended, slot_of(op));
      }
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

constexpr const char* summary =
    "cluster_dsmem_rank_remap_atomic_incdec: 16 old values, 16 final words (10 wrapped), 32 unchanged words";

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
  // The wrong-peer control runs in the same test and must miss every intended word. Word 4 is 0 in every
  // block, so its 4 returned values are the same under both mappings.
  if (check(true, false, old_mismatches, final_mismatches) != 1 || old_mismatches != 12 || final_mismatches != 16) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 12 and 16\n",
                 old_mismatches, final_mismatches);
    return 1;
  }
  std::printf("%s; wrong-peer control rejected 12 old values and 16 final words\n", summary);
  return 0;
}
