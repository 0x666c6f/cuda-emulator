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

using Words = std::array<uint16_t, 3>;
enum class Control { none, wrong_first, wrong_final, widened };
alignas(128) thread_local uint32_t backing[2048];
// The first payload is at byte 3 and the second is at byte 10.
constexpr unsigned first_slot = 3;
constexpr unsigned final_slot = 10;
constexpr unsigned slots = 12;
alignas(4) __shared__ uint8_t words[slots];

struct Record {
  Words first;
  Words final;
  Words local_first;
  Words local_final;
  bool mapping_ok;
};

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

uint8_t initial_word(unsigned bid, unsigned slot) {
  return static_cast<uint8_t>(0x80u | ((bid * 13 + slot * 7) & 0x7fu));
}

Words read_triplet(const uint8_t* payload, bool widened) {
  const uint8_t right = payload[1];
  uint16_t value = payload[0];
  if (widened) {
    // Model a little-endian 16-bit read without requiring an unaligned access.
    value |= static_cast<uint16_t>(right) << 8;
  }
  return {payload[-1], value, right};
}

void load_kernel(Record* records, Control control) {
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
    auto* first = static_cast<uint8_t*>(__cluster_map_shared_rank(&words[first_slot], first_rank));
    auto* final = static_cast<uint8_t*>(
        __cluster_map_shared_rank(first + (final_slot - first_slot), final_rank));
    record.mapping_ok = first != final && __isClusterShared(first) && __isClusterShared(final) &&
                        !__isCtaShared(first) && !__isCtaShared(final) &&
                        __cluster_query_shared_rank(first) == first_rank &&
                        __cluster_query_shared_rank(final) == final_rank;
    if (record.mapping_ok) {
      record.first = read_triplet(first, control == Control::widened);
      record.final = read_triplet(final, control == Control::widened);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    records[bid].local_first = read_triplet(&words[first_slot], false);
    records[bid].local_final = read_triplet(&words[final_slot], false);
  }
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

Words expected_words(unsigned bid, unsigned slot) {
  return {initial_word(bid, slot - 1), initial_word(bid, slot), initial_word(bid, slot + 1)};
}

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
  if (cudaLaunchKernelEx(&cfg, load_kernel, records.data(), control) != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: launch failed\n", shape.name);
    return 2;
  }

  // Explicit source ranks in X-major order for a 2x2x2 cluster.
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
    const auto peer_block = [&](unsigned peer) {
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
      if (control == Control::widened) mode = "widened-load";
      std::printf("BLOCK %s %s %u %u", mode,
                  shape.name, bid, static_cast<unsigned>(record.mapping_ok));
      for (const auto* group : {&record.first, &record.final, &record.local_first, &record.local_final}) {
        for (uint16_t word : *group) std::printf(" %04x", static_cast<unsigned>(word));
      }
      std::putchar('\n');
    }
    if (!record.mapping_ok || record.local_first != expected_words(bid, first_slot) ||
        record.local_final != expected_words(bid, final_slot)) {
      std::fprintf(stderr, "ERROR %s block %u: peer mapping or local check failed\n", shape.name, bid);
      return 2;
    }
    const Words first = expected_words(peer_block(first_peers[rank]), first_slot);
    const Words final = expected_words(peer_block(final_peers[rank]), final_slot);
    Words expected_first = control == Control::wrong_first
                                     ? expected_words(peer_block(wrong_first_peers[rank]), first_slot) : first;
    Words expected_final = control == Control::wrong_final
                                     ? expected_words(peer_block(wrong_final_peers[rank]), final_slot) : final;
    if (control == Control::widened) {
      expected_first[1] += 256u * expected_first[2];
      expected_final[1] += 256u * expected_final[2];
    }
    if (record.first != expected_first || record.final != expected_final) {
      std::fprintf(stderr, "ERROR %s block %u: peer payload or guard check failed\n", shape.name, bid);
      return 2;
    }
    if (record.first[1] != first[1]) ++first_mismatches;
    if (record.final[1] != final[1]) ++final_mismatches;
  }
  if (first_mismatches != 0 || final_mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u intermediate and %u final byte payloads differ\n",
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
    } else if (control == Control::none && std::strcmp(argv[i], "--widened-load-control") == 0) {
      control = Control::widened;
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
    std::puts("cluster_dsmem_rank_remap_read8_offsets: 32 final payloads, 32 intermediate payloads, "
              "128 remote guard bytes, 192 local bytes");
  }
  return result;
}
