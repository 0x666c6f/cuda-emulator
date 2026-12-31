// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

enum class Control { none, wrong_first, wrong_final };
alignas(128) thread_local uint32_t backing[2048];
// Word slots 1 and 4 are aligned at byte offsets 4 and 16.
constexpr unsigned first_slot = 1;
constexpr unsigned final_slot = 4;
constexpr unsigned slots = 6;
alignas(4) __shared__ uint32_t words[slots];

struct Record {
  std::array<uint32_t, slots> local;
  bool mapping_ok;
};

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

uint32_t initial_word(unsigned bid, unsigned slot) {
  return 0xc0000000u | (bid << 16) | (slot << 8) | (bid * 7 + slot);
}

uint32_t first_payload(unsigned writer_bid) {
  return 0x20406080u | (writer_bid << 24) | ((31u ^ writer_bid) << 16) |
         (writer_bid << 8) | (31u ^ writer_bid);
}

uint32_t final_payload(unsigned writer_bid) {
  return 0xa0c0e020u | ((31u ^ writer_bid) << 24) | (writer_bid << 16) |
         ((31u ^ writer_bid) << 8) | writer_bid;
}

void store_kernel(Record* records, Control control) {
  const unsigned bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) words[slot] = initial_word(bid, slot);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[bid];
    // Both destinations are relative to the original reader. Each control
    // changes one requested rank, leaving the other requested rank intact.
    const unsigned first_rank = rank ^ (control == Control::wrong_first ? 4u : 1u);
    const unsigned final_rank = rank ^ (control == Control::wrong_final ? 5u : 3u);
    auto* first = static_cast<uint32_t*>(__cluster_map_shared_rank(&words[first_slot], first_rank));
    auto* final = static_cast<uint32_t*>(
        __cluster_map_shared_rank(first + (final_slot - first_slot), final_rank));
    record.mapping_ok = first != final && __isClusterShared(first) && __isClusterShared(final) &&
                        !__isCtaShared(first) && !__isCtaShared(final) &&
                        __cluster_query_shared_rank(first) == first_rank &&
                        __cluster_query_shared_rank(final) == final_rank;
    if (record.mapping_ok) {
      // Each rank permutation is bijective, so each word has one writer.
      *first = first_payload(bid);
      *final = final_payload(bid);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) records[bid].local[slot] = words[slot];
  }
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

int check(const Shape& shape, Control control, bool capture) {
  const auto g = shape.grid;
  const auto c = shape.cluster;
  const unsigned size = c.x * c.y * c.z;
  const unsigned blocks = g.x * g.y * g.z;
  std::vector<Record> records(blocks);
  register_shared();
  emu::blocks_together(size, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = c.x;
  attr.val.clusterDim.y = c.y;
  attr.val.clusterDim.z = c.z;
  const cudaLaunchConfig_t cfg{g, dim3(32, 1, 1), 0, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, store_kernel, records.data(), control) != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: launch failed\n", shape.name);
    return 2;
  }

  // Explicit writer ranks for each destination in a 2x2x2 cluster.
  // Each writer-to-destination permutation is its own inverse.
  constexpr unsigned first_peers[] = {1, 0, 3, 2, 5, 4, 7, 6};
  constexpr unsigned final_peers[] = {3, 2, 1, 0, 7, 6, 5, 4};
  constexpr unsigned wrong_first_peers[] = {4, 5, 6, 7, 0, 1, 2, 3};
  constexpr unsigned wrong_final_peers[] = {5, 4, 7, 6, 1, 0, 3, 2};
  unsigned first_mismatches = 0;
  unsigned final_mismatches = 0;
  for (unsigned bid = 0; bid < blocks; ++bid) {
    const unsigned x = bid % g.x;
    const unsigned y = (bid / g.x) % g.y;
    const unsigned z = bid / (g.x * g.y);
    const unsigned rank = x % c.x + c.x * (y % c.y + c.y * (z % c.z));
    const auto writer_block = [&](unsigned peer) {
      const unsigned px = x - x % c.x + peer % c.x;
      const unsigned py = y - y % c.y + (peer / c.x) % c.y;
      const unsigned pz = z - z % c.z + peer / (c.x * c.y);
      return px + g.x * (py + g.y * pz);
    };
    const auto& record = records[bid];
    if (capture) {
      const char* mode = "transpose";
      if (control == Control::wrong_first) mode = "wrong-first-hop";
      if (control == Control::wrong_final) mode = "wrong-final-hop";
      std::printf("BLOCK %s %s %u %u", mode,
                  shape.name, bid, static_cast<unsigned>(record.mapping_ok));
      for (uint32_t word : record.local) std::printf(" %08x", static_cast<unsigned>(word));
      std::putchar('\n');
    }
    if (!record.mapping_ok) {
      std::fprintf(stderr, "ERROR %s block %u: peer mapping failed\n", shape.name, bid);
      return 2;
    }
    const auto first = first_payload(writer_block(first_peers[rank]));
    const auto final = final_payload(writer_block(final_peers[rank]));
    const auto expected_first = control == Control::wrong_first
                                    ? first_payload(writer_block(wrong_first_peers[rank])) : first;
    const auto expected_final = control == Control::wrong_final
                                    ? final_payload(writer_block(wrong_final_peers[rank])) : final;
    for (unsigned slot = 0; slot < slots; ++slot) {
      const auto expected = slot == first_slot ? expected_first
                          : slot == final_slot ? expected_final
                                               : initial_word(bid, slot);
      if (record.local[slot] != expected) {
        std::fprintf(stderr, "ERROR %s block %u word slot %u: store or guard check failed\n",
                     shape.name, bid, slot);
        return 2;
      }
    }
    if (record.local[first_slot] != first) ++first_mismatches;
    if (record.local[final_slot] != final) ++final_mismatches;
  }
  if (first_mismatches != 0 || final_mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u first-hop and %u final-hop stores differ\n",
                 shape.name, first_mismatches, final_mismatches);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Control control = Control::none;
  bool capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (control == Control::none && std::strcmp(argv[i], "--wrong-first-hop-control") == 0) {
      control = Control::wrong_first;
    } else if (control == Control::none && std::strcmp(argv[i], "--wrong-final-hop-control") == 0) {
      control = Control::wrong_final;
    } else {
      return 2;
    }
  }
  const Shape cases[] = {
      {"x-pair", dim3(4, 2, 2), dim3(2, 2, 2)},
      {"z-pair", dim3(2, 2, 4), dim3(2, 2, 2)},
  };
  int result = 0;
  for (const auto& shape : cases) {
    const int status = check(shape, control, capture);
    if (status > result) result = status;
  }
  if (result == 0) {
    std::puts("cluster_dsmem_rank_remap_write32_wrong_hop: 32 first-hop word stores, 32 final-hop word stores, "
              "512 untouched bytes");
  }
  return result;
}
