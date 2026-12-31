// SPDX-License-Identifier: Apache-2.0
// Isolated CPU-first fixture for local-versus-remote static __shared__
// endpoint write/read controls launched via cudaLaunchKernelEx with
// cudaLaunchAttributeClusterDimension across the three frozen job 1329
// noncubic cluster shapes (1x2x4, 4x2x1, 1x3x2).
// Separate from PR #846 (read-only static rank mapping) and PR #859
// (dynamic shared-memory ring writes): endpoints rank 0 and rank size-1
// remotely write 64-bit payloads into each other's static __shared__ inbox
// while interior ranks remain untouched, all static neighbor slots stay
// bit-exact, local-vs-remote address predicates are verified, and an
// intentional --wrong-rank-control proves mismatch detection.

#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kThreadsPerBlock = 32;
constexpr uint64_t kGuardSentinel = 0xCAFEBABE12345678ULL;

alignas(128) thread_local uint32_t g_backing_smem[2048];
__shared__ uint32_t g_static_slot[8];

void register_smem() { emu::shared_region(g_backing_smem, sizeof(g_backing_smem)); }

uint32_t linear_block_id(uint3 bidx, dim3 gdim) {
  return bidx.x + gdim.x * (bidx.y + gdim.y * bidx.z);
}

uint32_t linear_cluster_id(dim3 cidx, dim3 cgdim) {
  return cidx.x + cgdim.x * (cidx.y + cgdim.y * cidx.z);
}

uint32_t make_endpoint_lo(uint32_t cluster_id, uint32_t src_rank) {
  return 0xE1000000u ^ (cluster_id * 0x01030507u) ^ (src_rank * 0x00001729u);
}

uint32_t make_endpoint_hi(uint32_t cluster_id, uint32_t src_rank) {
  return 0x1E000000u ^ (cluster_id * 0x0005070Bu) ^ (src_rank * 0x00003141u);
}

uint32_t make_inbox_sentinel_lo(uint32_t block_id) {
  return 0x77000000u ^ (block_id * 0x00010203u);
}

uint32_t make_inbox_sentinel_hi(uint32_t block_id) {
  return 0x88000000u ^ (block_id * 0x00030201u);
}

uint32_t make_neighbor_word(uint32_t block_id, uint32_t slot) {
  return 0x4E470000u ^ (block_id * 0x00010007u) ^ (slot * 0x00006B3Du);
}

struct CaseSpec {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

struct BlockRecord {
  uint32_t cluster_id;
  uint32_t rank;
  uint32_t size;
  uint32_t recv_lo;
  uint32_t recv_hi;
  uint32_t local_pred_ok;
  uint32_t remote_pred_ok;
  uint32_t neighbors_ok;
};

struct LaunchState {
  BlockRecord* records;
  std::atomic<uint32_t>* callbacks;
};

void static_endpoint_kernel(LaunchState state) {
  const uint32_t tid = threadIdx.x;
  const uint32_t bid = linear_block_id(blockIdx, gridDim);
  const uint32_t cid = linear_cluster_id(__clusterIdx(), __clusterGridDimInClusters());
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();

  if (tid == 0) {
    g_static_slot[0] = make_neighbor_word(bid, 0);
    g_static_slot[1] = make_neighbor_word(bid, 1);
    g_static_slot[2] = make_inbox_sentinel_lo(bid);
    g_static_slot[3] = make_inbox_sentinel_hi(bid);
    g_static_slot[4] = make_neighbor_word(bid, 4);
    g_static_slot[5] = make_neighbor_word(bid, 5);
    g_static_slot[6] = make_neighbor_word(bid, 6);
    g_static_slot[7] = make_neighbor_word(bid, 7);
  }
  __syncthreads();
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t local_pred_ok = 1;
  uint32_t remote_pred_ok = 1;

  if (tid == 0) {
    auto* self_ptr = static_cast<uint32_t*>(__cluster_map_shared_rank(&g_static_slot[2], rank));
    if (self_ptr != &g_static_slot[2]) local_pred_ok = 0;
    if (!__isCtaShared(self_ptr) || !__isClusterShared(self_ptr)) local_pred_ok = 0;
    if (__cluster_query_shared_rank(self_ptr) != rank) local_pred_ok = 0;

    if (rank == 0u || rank == size - 1u) {
      const uint32_t dst_rank = (rank == 0u) ? (size - 1u) : 0u;
      auto* dst_lo = static_cast<uint32_t*>(__cluster_map_shared_rank(&g_static_slot[2], dst_rank));
      auto* dst_hi = static_cast<uint32_t*>(__cluster_map_shared_rank(&g_static_slot[3], dst_rank));

      if (dst_lo == &g_static_slot[2] || dst_hi == &g_static_slot[3]) remote_pred_ok = 0;
      if (__isCtaShared(dst_lo) || __isCtaShared(dst_hi)) remote_pred_ok = 0;
      if (!__isClusterShared(dst_lo) || !__isClusterShared(dst_hi)) remote_pred_ok = 0;
      if (__cluster_query_shared_rank(dst_lo) != dst_rank) remote_pred_ok = 0;
      if (__cluster_query_shared_rank(dst_hi) != dst_rank) remote_pred_ok = 0;

      *dst_lo = make_endpoint_lo(cid, rank);
      *dst_hi = make_endpoint_hi(cid, rank);
    } else {
      // Interior ranks verify remote endpoint address predicates without writing.
      auto* ep0 = static_cast<uint32_t*>(__cluster_map_shared_rank(&g_static_slot[2], 0u));
      if (ep0 == &g_static_slot[2] || __isCtaShared(ep0) || !__isClusterShared(ep0) ||
          __cluster_query_shared_rank(ep0) != 0u) {
        remote_pred_ok = 0;
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (tid == 0) {
    uint32_t neighbors_ok = 1;
    const uint32_t neighbor_slots[6] = {0u, 1u, 4u, 5u, 6u, 7u};
    for (uint32_t s : neighbor_slots) {
      if (g_static_slot[s] != make_neighbor_word(bid, s)) {
        neighbors_ok = 0;
      }
    }

    state.records[bid] = BlockRecord{
        cid,
        rank,
        size,
        g_static_slot[2],
        g_static_slot[3],
        local_pred_ok,
        remote_pred_ok,
        neighbors_ok,
    };
    state.callbacks->fetch_add(1u, std::memory_order_relaxed);
  }
}

bool run_case(const CaseSpec& spec, bool wrong_rank_control) {
  const uint32_t total_blocks = spec.grid.x * spec.grid.y * spec.grid.z;
  const uint32_t cluster_size = spec.cluster.x * spec.cluster.y * spec.cluster.z;

  const size_t payload_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_bytes = sizeof(uint64_t) + payload_bytes + sizeof(uint64_t);
  std::vector<uint8_t> raw(total_bytes, 0);
  std::memcpy(raw.data(), &kGuardSentinel, sizeof(kGuardSentinel));
  std::memcpy(raw.data() + sizeof(uint64_t) + payload_bytes, &kGuardSentinel, sizeof(kGuardSentinel));
  auto* records = reinterpret_cast<BlockRecord*>(raw.data() + sizeof(uint64_t));

  std::atomic<uint32_t> callbacks{0};

  register_smem();
  emu::blocks_together(cluster_size, register_smem);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = spec.cluster.x;
  attr.val.clusterDim.y = spec.cluster.y;
  attr.val.clusterDim.z = spec.cluster.z;

  const cudaLaunchConfig_t cfg = {
      spec.grid,
      dim3(kThreadsPerBlock, 1, 1),
      0,
      nullptr,
      &attr,
      1,
  };

  const int err = cudaLaunchKernelEx(&cfg, static_endpoint_kernel, LaunchState{records, &callbacks});
  if (err != static_cast<int>(cudaSuccess)) {
    std::fprintf(stderr, "FAIL %s: cudaLaunchKernelEx returned %d\n", spec.name, err);
    return false;
  }

  if (callbacks.load(std::memory_order_relaxed) != total_blocks) {
    std::fprintf(stderr, "FAIL %s: callbacks=%u expected=%u\n", spec.name,
                 callbacks.load(std::memory_order_relaxed), total_blocks);
    return false;
  }

  uint64_t head_guard = 0;
  uint64_t tail_guard = 0;
  std::memcpy(&head_guard, raw.data(), sizeof(head_guard));
  std::memcpy(&tail_guard, raw.data() + sizeof(uint64_t) + payload_bytes, sizeof(tail_guard));
  if (head_guard != kGuardSentinel || tail_guard != kGuardSentinel) {
    std::fprintf(stderr, "FAIL %s: output buffer guard corrupted\n", spec.name);
    return false;
  }

  for (uint32_t bid = 0; bid < total_blocks; ++bid) {
    const BlockRecord& rec = records[bid];
    if (rec.size != cluster_size) {
      std::fprintf(stderr, "FAIL %s bid=%u: size=%u expected=%u\n", spec.name, bid, rec.size, cluster_size);
      return false;
    }
    if (!rec.local_pred_ok) {
      std::fprintf(stderr, "FAIL %s bid=%u: local static shared-memory predicate mismatch\n", spec.name, bid);
      return false;
    }
    if (!rec.remote_pred_ok) {
      std::fprintf(stderr, "FAIL %s bid=%u: remote static shared-memory predicate mismatch\n", spec.name, bid);
      return false;
    }
    if (!rec.neighbors_ok) {
      std::fprintf(stderr, "FAIL %s bid=%u: untouched static neighbor word corrupted\n", spec.name, bid);
      return false;
    }

    uint32_t want_lo = 0;
    uint32_t want_hi = 0;
    if (rec.rank == 0u || rec.rank == rec.size - 1u) {
      const uint32_t peer_rank = (rec.rank == 0u) ? (rec.size - 1u) : 0u;
      const uint32_t expected_src = wrong_rank_control ? rec.rank : peer_rank;
      want_lo = make_endpoint_lo(rec.cluster_id, expected_src);
      want_hi = make_endpoint_hi(rec.cluster_id, expected_src);
    } else {
      want_lo = make_inbox_sentinel_lo(bid);
      want_hi = make_inbox_sentinel_hi(bid);
    }

    if (rec.recv_lo != want_lo || rec.recv_hi != want_hi) {
      std::fprintf(stderr,
                   "FAIL %s bid=%u cid=%u rank=%u: recv=(0x%08x,0x%08x) expected=(0x%08x,0x%08x)\n",
                   spec.name, bid, rec.cluster_id, rec.rank, rec.recv_lo, rec.recv_hi, want_lo, want_hi);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_rank_control = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--wrong-rank-control") == 0) {
      wrong_rank_control = true;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 2;
    }
  }

  const CaseSpec cases[] = {
      {"noncubic_1x2x4_grid_2x2x4", dim3(2, 2, 4), dim3(1, 2, 4)},
      {"noncubic_4x2x1_grid_4x4x1", dim3(4, 4, 1), dim3(4, 2, 1)},
      {"noncubic_1x3x2_grid_2x3x2", dim3(2, 3, 2), dim3(1, 3, 2)},
  };

  int failed = 0;
  for (const CaseSpec& c : cases) {
    if (!run_case(c, wrong_rank_control)) {
      ++failed;
    }
  }
  if (failed != 0) {
    return 1;
  }
  std::printf("cluster_dsmem_static_endpoint_controls: 3 cases, 44 blocks, 0 mismatches\n");
  return 0;
}
