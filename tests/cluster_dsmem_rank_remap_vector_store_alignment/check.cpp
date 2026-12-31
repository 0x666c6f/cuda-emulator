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
  bool mapping_ok;
};

uint4 pattern(unsigned block, unsigned slot) {
  const uint32_t tag = (block << 12) | (slot << 4);
  return {0x81000000u | tag, 0x92000001u | tag, 0xa3000002u | tag, 0xb4000003u | tag};
}

uint4 written_vector(unsigned writer, unsigned slot) {
  const uint32_t tag = (writer << 12) | (slot << 4);
  return {0x41000004u | tag, 0x52000005u | tag, 0x63000006u | tag, 0x74000007u | tag};
}

bool equal(uint4 a, uint4 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

void store_kernel(Record* records, bool wrong_peer) {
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
      auto* tail = static_cast<uint4*>(__cluster_map_shared_rank(&words[tail_slot], peer));
      record.mapping_ok = __isClusterShared(tail) && !__isCtaShared(tail) &&
                          __cluster_query_shared_rank(tail) == peer;
      if (record.mapping_ok) *tail = written_vector(block, tail_slot);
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
  if (cudaLaunchKernelEx(&cfg, store_kernel, records.data(), wrong_peer) != cudaSuccess) {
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
      for (const auto& v : record.local) print(v);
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
      if ((!receiver || slot != tail_slot) && !equal(record.local[slot], pattern(block, slot))) {
        std::fprintf(stderr, "ERROR block %u: guard vector %u changed\n", block, slot);
        return 2;
      }
    }
    if (receiver) {
      const unsigned sender = cluster_base + rank - 2;
      const unsigned expected_sender = wrong_peer ? (sender ^ 1u) : sender;
      const uint4 got = record.local[tail_slot];
      if (!equal(got, written_vector(expected_sender, tail_slot))) {
        std::fprintf(stderr, "ERROR block %u: last vector differs\n", block);
        return 2;
      }
      if (!equal(got, written_vector(sender, tail_slot))) ++mismatches;
    }
  }
  if (mismatches) {
    std::fprintf(stderr, "FAIL: %u boundary vector stores differ\n", mismatches);
    return 1;
  }
  std::puts("cluster_dsmem_rank_remap_vector_store_alignment: 4 boundary vectors, 1984 untouched bytes");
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
