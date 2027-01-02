// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kWords = 8;
constexpr unsigned kInbox = 2;

alignas(128) thread_local uint32_t backing[2048];
__shared__ uint32_t words[kWords];

struct Record {
  uint32_t words[kWords];
  bool mapping_ok;
};

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

uint32_t initial_word(unsigned bid, unsigned slot) {
  return 0x61000000u | (bid << 8) | slot;
}

uint32_t sent_word(unsigned cluster, unsigned rank, unsigned slot) {
  return 0xaf000000u | (cluster << 16) | (rank << 8) | slot;
}

void store_kernel(Record* records, bool cycle_peer) {
  const unsigned bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const auto cluster = __clusterIdx();
  const auto cluster_grid = __clusterGridDimInClusters();
  const unsigned cid = cluster.x + cluster_grid.x * (cluster.y + cluster_grid.y * cluster.z);
  const unsigned rank = __clusterRelativeBlockRank();

  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < kWords; ++slot) {
      words[slot] = initial_word(bid, slot);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    bool mapping_ok = true;
    // One writer per cluster keeps the intermediate inbox untouched
    // in the positive run and makes stray writes visible in the readback.
    const unsigned writer = cid == 0 ? 1 : 6;
    if (rank == writer) {
      const auto xyz = __clusterRelativeBlockIdx();
      const unsigned peer_y = xyz.y ^ 1u;
      const unsigned first_rank = xyz.x + 2 * peer_y + 4 * xyz.z;
      // The second hop transposes X and Z in the intermediate coordinates.
      // The control instead rotates those coordinates from XYZ to YZX.
      const unsigned final_rank = cycle_peer ? peer_y + 2 * xyz.z + 4 * xyz.x
                                             : xyz.z + 2 * peer_y + 4 * xyz.x;
      auto* local = &words[kInbox];
      auto* first = static_cast<uint32_t*>(__cluster_map_shared_rank(local, first_rank));
      auto* final = static_cast<uint32_t*>(__cluster_map_shared_rank(first, final_rank));
      mapping_ok = first != final && __isClusterShared(first) && __isClusterShared(final) &&
                   !__isCtaShared(first) && !__isCtaShared(final) &&
                   __cluster_query_shared_rank(first) == first_rank &&
                   __cluster_query_shared_rank(final) == final_rank;
      if (mapping_ok) {
        final[0] = sent_word(cid, rank, kInbox);
        final[1] = sent_word(cid, rank, kInbox + 1);
      }
    }
    records[bid].mapping_ok = mapping_ok;
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < kWords; ++slot) {
      records[bid].words[slot] = words[slot];
    }
  }
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

int check(const Shape& shape, bool cycle_peer) {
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
  if (cudaLaunchKernelEx(&cfg, store_kernel, records.data(), cycle_peer) != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: launch failed\n", shape.name);
    return 2;
  }

  unsigned final_mismatches = 0;
  for (unsigned bid = 0; bid < blocks; ++bid) {
    const unsigned x = bid % g.x;
    const unsigned y = (bid / g.x) % g.y;
    const unsigned z = bid / (g.x * g.y);
    const unsigned cid = x / c.x + (g.x / c.x) * (y / c.y + (g.y / c.y) * (z / c.z));
    const unsigned rank = x % c.x + c.x * (y % c.y + c.y * (z % c.z));
    if (!records[bid].mapping_ok) {
      std::fprintf(stderr, "ERROR %s block %u: peer mapping failed\n", shape.name, bid);
      return 2;
    }
    const unsigned writer_by_cluster[] = {1, 6};
    const unsigned transposed_by_cluster[] = {6, 1};
    const unsigned cycled_by_cluster[] = {5, 2};
    const unsigned writer = writer_by_cluster[cid];
    const unsigned transposed = transposed_by_cluster[cid];
    const unsigned cycled = cycled_by_cluster[cid];
    for (unsigned slot = 0; slot < kWords; ++slot) {
      const bool inbox = slot == kInbox || slot == kInbox + 1;
      const uint32_t original = initial_word(bid, slot);
      const uint32_t sent = sent_word(cid, writer, slot);
      const uint32_t normal = inbox && rank == transposed ? sent : original;
      const uint32_t control = inbox && rank == cycled ? sent : original;
      const uint32_t actual = records[bid].words[slot];
      if (inbox && rank == transposed && actual != normal) ++final_mismatches;
      if (actual != (cycle_peer ? control : normal)) {
        std::fprintf(stderr, "ERROR %s block %u word %u: unexpected value %08x\n",
                     shape.name, bid, slot, actual);
        return 2;
      }
    }
  }
  if (final_mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u final-peer payload words differ\n", shape.name, final_mismatches);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const bool cycle_peer = argc == 2 && std::strcmp(argv[1], "--axis-cycle-control") == 0;
  if (argc != 1 && !cycle_peer) return 2;
  const Shape cases[] = {
      {"x-pair", dim3(4, 2, 2), dim3(2, 2, 2)},
      {"z-pair", dim3(2, 2, 4), dim3(2, 2, 2)},
  };
  int result = 0;
  for (const auto& shape : cases) {
    const int status = check(shape, cycle_peer);
    if (status > result) result = status;
  }
  if (result == 0) {
    std::puts("cluster_dsmem_rank_remap_axis_store: 32 blocks, 8 exact stores, 248 untouched words");
  }
  return result;
}
