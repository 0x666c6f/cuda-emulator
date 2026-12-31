// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned samples = 3;
constexpr unsigned slots = 18;
constexpr unsigned cluster_blocks = 8;
constexpr unsigned grid_blocks = 16;
enum class Control { none, wrong_first, wrong_second };

static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);
alignas(16) __shared__ uint4 words[slots];
alignas(128) thread_local uint32_t backing[2048];

struct Triplet {
  uint4 before;
  uint4 payload;
  uint4 after;
};

struct Record {
  Triplet remote[2][samples];
  uint4 local[slots];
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

void load_kernel(Record* records, Control control) {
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
    for (unsigned sample = 0; sample < samples; ++sample) {
      // Each stream advances 48 bytes and selects a different peer on each step.
      // The first stream starts at byte 16 and the second at byte 160.
      const unsigned first_slot = 1 + 3 * sample;
      const unsigned first_rank = rank ^ ((control == Control::wrong_first ? 4u : 1u) + sample);
      const unsigned second_rank = rank ^ ((control == Control::wrong_second ? 1u : 4u) + sample);
      const auto* first = static_cast<uint4*>(__cluster_map_shared_rank(&words[first_slot], first_rank));
      const auto* second = static_cast<uint4*>(__cluster_map_shared_rank(first + 9, second_rank));
      if (!__isClusterShared(first) || !__isClusterShared(second) ||
          __isCtaShared(first) || __isCtaShared(second) ||
          __cluster_query_shared_rank(first) != first_rank ||
          __cluster_query_shared_rank(second) != second_rank) {
        record.mapping_ok = false;
        break;
      }
      record.remote[0][sample] = {first[-1], *first, first[1]};
      record.remote[1][sample] = {second[-1], *second, second[1]};
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < slots; ++slot) records[block].local[slot] = words[slot];
  }
}

int check(Control control, bool capture) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), 0, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, load_kernel, records.data(), control) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  constexpr unsigned offsets[2][samples] = {{16, 64, 112}, {160, 208, 256}};
  // Rows index the requested stream. Columns list the peer mask per vector.
  constexpr unsigned masks[2][samples] = {{1, 2, 3}, {4, 5, 6}};
  unsigned mismatches[2]{};
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", control == Control::none ? "stride" :
                  control == Control::wrong_first ? "wrong-first-peer" : "wrong-second-peer",
                  block, static_cast<unsigned>(record.mapping_ok));
      const auto print = [](uint4 v) { std::printf(" %08x %08x %08x %08x", v.x, v.y, v.z, v.w); };
      for (const auto& stream : record.remote) {
        for (const auto& t : stream) {
          print(t.before);
          print(t.payload);
          print(t.after);
        }
      }
      for (const auto& v : record.local) print(v);
      std::putchar('\n');
    }
    if (!record.mapping_ok) {
      std::fprintf(stderr, "ERROR block %u: peer mapping failed\n", block);
      return 2;
    }
    for (unsigned slot = 0; slot < slots; ++slot) {
      if (!equal(record.local[slot], pattern(block, slot))) {
        std::fprintf(stderr, "ERROR block %u: local vector %u changed\n", block, slot);
        return 2;
      }
    }

    const unsigned cluster_base = block - block % cluster_blocks;
    const unsigned rank = block % cluster_blocks;
    for (unsigned stream = 0; stream < 2; ++stream) {
      const bool wrong = stream == 0 ? control == Control::wrong_first : control == Control::wrong_second;
      for (unsigned sample = 0; sample < samples; ++sample) {
        const unsigned expected_peer = cluster_base + (rank ^ masks[wrong ? 1 - stream : stream][sample]);
        const unsigned original_peer = cluster_base + (rank ^ masks[stream][sample]);
        const unsigned slot = offsets[stream][sample] / sizeof(uint4);
        const Triplet& got = record.remote[stream][sample];
        if (!equal(got.before, pattern(expected_peer, slot - 1)) ||
            !equal(got.payload, pattern(expected_peer, slot)) ||
            !equal(got.after, pattern(expected_peer, slot + 1))) {
          std::fprintf(stderr, "ERROR block %u stream %u offset %u: remote vector or guard differs\n",
                       block, stream, offsets[stream][sample]);
          return 2;
        }
        if (!equal(got.payload, pattern(original_peer, slot))) ++mismatches[stream];
      }
    }
  }
  if (mismatches[0] || mismatches[1]) {
    std::fprintf(stderr, "FAIL: %u first-stream and %u second-stream vector payloads differ\n",
                 mismatches[0], mismatches[1]);
    return 1;
  }
  std::puts("cluster_dsmem_rank_remap_read_vector_stride: 48 vectors per stream, "
            "3072 remote guard bytes, 4608 local bytes");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Control control = Control::none;
  bool capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (control == Control::none && std::strcmp(argv[i], "--wrong-first-peer") == 0) {
      control = Control::wrong_first;
    } else if (control == Control::none && std::strcmp(argv[i], "--wrong-second-peer") == 0) {
      control = Control::wrong_second;
    } else {
      return 2;
    }
  }
  return check(control, capture);
}
