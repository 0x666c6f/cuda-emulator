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

using Words = std::array<uint32_t, 3>;
alignas(128) thread_local uint32_t backing[2048];
__shared__ uint32_t words[3];

struct Record {
  Words first;
  Words final;
  Words local;
  bool mapping_ok;
};

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

uint32_t initial_word(unsigned bid, unsigned slot) {
  // Payloads distinguish every block. The two guards distinguish the left
  // and right offsets and remain comparable when the control changes peer.
  return slot == 1 ? 0x81000000u | (bid << 12) | 0x35bu : 0x6a170000u | slot;
}

Words read_triplet(const uint32_t* payload) {
  return {payload[-1], payload[0], payload[1]};
}

void load_kernel(Record* records, bool forward) {
  const unsigned bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const unsigned rank = __clusterRelativeBlockRank();
  const unsigned size = __clusterSizeInBlocks();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < 3; ++slot) words[slot] = initial_word(bid, slot);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    const unsigned first_rank = (rank + 2) % size;
    // Reflection switches rank parity on these even cluster sizes. The
    // forward control keeps parity and therefore reaches a distinct peer.
    const unsigned final_rank = forward ? (first_rank + 2) % size : size - 1 - first_rank;
    auto* local = &words[1];
    auto* first = static_cast<uint32_t*>(__cluster_map_shared_rank(local, first_rank));
    auto* final = static_cast<uint32_t*>(__cluster_map_shared_rank(first, final_rank));

    auto& record = records[bid];
    record.mapping_ok = first != final && __isClusterShared(first) && __isClusterShared(final) &&
                        !__isCtaShared(first) && !__isCtaShared(final) &&
                        __cluster_query_shared_rank(first) == first_rank &&
                        __cluster_query_shared_rank(final) == final_rank;
    if (record.mapping_ok) {
      record.first = read_triplet(first);
      record.final = read_triplet(final);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) records[bid].local = read_triplet(&words[1]);
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
  const unsigned* reversed_ranks;
};

Words expected_words(unsigned bid) {
  return {initial_word(bid, 0), initial_word(bid, 1), initial_word(bid, 2)};
}

int check(const Shape& shape, bool forward) {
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
  if (cudaLaunchKernelEx(&cfg, load_kernel, records.data(), forward) != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: launch failed\n", shape.name);
    return 2;
  }

  unsigned mismatches = 0;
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
    const Words first = expected_words(peer_block((rank + 2) % size));
    const Words final = expected_words(peer_block(shape.reversed_ranks[rank]));
    const Words alternate = expected_words(peer_block((rank + 4) % size));
    if (!record.mapping_ok || record.first != first ||
        record.local != expected_words(bid) || record.final[0] != final[0] ||
        record.final[2] != final[2] || (forward && record.final != alternate)) {
      std::fprintf(stderr, "ERROR %s block %u: peer, guard, or local check failed\n", shape.name, bid);
      return 2;
    }
    if (record.final[1] != final[1]) ++mismatches;
  }
  if (mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u final-peer payload words differ\n", shape.name, mismatches);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const bool forward = argc == 2 && std::strcmp(argv[1], "--forward-permutation-control") == 0;
  if (argc != 1 && !forward) return 2;
  const unsigned reversed8[] = {5, 4, 3, 2, 1, 0, 7, 6};
  const unsigned reversed6[] = {3, 2, 1, 0, 5, 4};
  const Shape cases[] = {
      {"1x2x4", dim3(2, 2, 4), dim3(1, 2, 4), reversed8},
      {"4x2x1", dim3(4, 4, 1), dim3(4, 2, 1), reversed8},
      {"1x3x2", dim3(2, 3, 2), dim3(1, 3, 2), reversed6},
  };
  int result = 0;
  for (const auto& shape : cases) {
    const int status = check(shape, forward);
    if (status > result) result = status;
  }
  if (result == 0) {
    std::puts("cluster_dsmem_rank_remap_reverse: 44 final payloads, 44 intermediate payloads, "
              "176 remote guard words, 132 local words");
  }
  return result;
}
