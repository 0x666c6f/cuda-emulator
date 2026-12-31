// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned slots = 16;
constexpr unsigned cluster_blocks = 4;
constexpr unsigned grid_blocks = 8;
constexpr unsigned tail_slot = slots - 1;

static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);
constexpr unsigned allocation_bytes = 256;
static_assert(slots * sizeof(uint4) == allocation_bytes && tail_slot * sizeof(uint4) == 240);
// The emulator requires extra backing after the declared shared allocation.
alignas(128) thread_local uint4 backing[512];

struct Record {
  uint4 local[slots];
  uint4 remote_guard;
  uint4 remote_tail;
  bool mapping_ok;
};

uint4 pattern(unsigned block, unsigned slot) {
  const uint32_t tag = (block << 12) | (slot << 4);
  return {0x81000000u | tag, 0x92000001u | tag, 0xa3000002u | tag, 0xb4000003u | tag};
}

bool equal(uint4 a, uint4 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void load_kernel(Record* records, bool wrong_peer) {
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
      const auto* tail = static_cast<uint4*>(__cluster_map_shared_rank(&words[tail_slot], peer));
      record.mapping_ok = __isClusterShared(tail) && !__isCtaShared(tail) &&
                          __cluster_query_shared_rank(tail) == peer;
      if (record.mapping_ok) {
        record.remote_guard = tail[-1];
        record.remote_tail = *tail;
      }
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
  if (cudaLaunchKernelEx(&cfg, load_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  unsigned mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", wrong_peer ? "wrong-peer" : "boundary",
                  block, static_cast<unsigned>(record.mapping_ok));
      const auto print = [](uint4 v) { std::printf(" %08x %08x %08x %08x", v.x, v.y, v.z, v.w); };
      if (block % cluster_blocks < 2) {
        print(record.remote_guard);
        print(record.remote_tail);
      }
      for (const auto& v : record.local) print(v);
      std::putchar('\n');
    }
    if (!record.mapping_ok) {
      std::fprintf(stderr, "ERROR block %u: peer mapping failed\n", block);
      return 2;
    }
    const unsigned rank = block % cluster_blocks;
    const unsigned cluster_base = block - rank;
    for (unsigned slot = 0; slot < slots; ++slot) {
      if (!equal(record.local[slot], pattern(block, slot))) {
        std::fprintf(stderr, "ERROR block %u: local vector %u changed\n", block, slot);
        return 2;
      }
    }
    if (rank < 2) {
      const unsigned intended_peer = cluster_base + rank + 2;
      const unsigned expected_peer = wrong_peer ? (intended_peer ^ 1u) : intended_peer;
      if (!equal(record.remote_guard, pattern(expected_peer, tail_slot - 1)) ||
          !equal(record.remote_tail, pattern(expected_peer, tail_slot))) {
        std::fprintf(stderr, "ERROR block %u: boundary payload or preceding remote guard differs\n", block);
        return 2;
      }
      if (!equal(record.remote_tail, pattern(intended_peer, tail_slot))) ++mismatches;
    }
  }
  if (mismatches) {
    std::fprintf(stderr, "FAIL: %u boundary vector loads differ\n", mismatches);
    return 1;
  }
  std::puts("cluster_dsmem_rank_remap_vector_load_end_boundary: 4 boundary vectors, 64 remote guard bytes, 2048 unchanged local bytes");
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
