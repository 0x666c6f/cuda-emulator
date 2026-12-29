// SPDX-License-Identifier: Apache-2.0
// Standalone CPU fixture for peer shared-memory (DSMEM) address ranges on merged #213.
// Checks first and last valid bytes, rank round trips across multidimensional clusters
// (matching the retained GB10 geometries in tests/cluster/gb10.json), and fail-closed
// rejection of invalid ranks and out-of-range addresses.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

constexpr size_t kGuardBytes = 4096;
constexpr size_t kMaxSmem = 4096;
constexpr size_t kStaticBytes = 97;  // odd size to cover unaligned first/last byte boundaries

// Heap-backed per-worker buffer so pad_before and pad_after sit outside both B.sm_cap and TLS.
struct WorkerRegion {
  alignas(128) uint8_t pad_before[64];
  alignas(128) uint8_t smem[kMaxSmem + kGuardBytes];
  alignas(128) uint8_t pad_after[64];
};
thread_local std::unique_ptr<WorkerRegion> worker_region;
__shared__ uint8_t static_buf[kStaticBytes];
uint8_t global_byte = 0x42;

uint8_t* dyn_base() { return worker_region->smem; }

void bind_region(size_t smem_bytes) {
  if (!worker_region) worker_region = std::make_unique<WorkerRegion>();
  emu::shared_region(worker_region->smem, smem_bytes + kGuardBytes);
}

void expect(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", what);
  _exit(1);
}

template <class V>
V* at_rank(V* p, uint32_t rank) {
  return static_cast<V*>(__cluster_map_shared_rank(p, rank));
}

uint32_t block_num() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }
uint8_t byte_pattern(uint32_t bnum, uint32_t tag) { return static_cast<uint8_t>((bnum * 37u + tag * 53u + 0x11u) & 0xFFu); }

void launch_range(dim3 grid, dim3 cluster, size_t smem_bytes, const std::function<void()>& body, bool non_portable = false) {
  const uint32_t csize = cluster.x * cluster.y * cluster.z;
  const uint32_t workers = csize > 1 ? csize : 1;
  bind_region(smem_bytes);
  emu::blocks_together(workers, [=] { bind_region(smem_bytes); });
  emu::run_grid(grid, 32, cluster, smem_bytes, body, non_portable);
}

// 1. First and last valid bytes of dynamic shared memory and static __shared__ arrays.
void check_first_and_last_bytes(dim3 grid, dim3 cluster, size_t smem_bytes, bool non_portable = false) {
  const uint32_t csize = cluster.x * cluster.y * cluster.z;
  const uint32_t total_blocks = grid.x * grid.y * grid.z;
  std::vector<uint32_t> checked(total_blocks, 0);

  launch_range(
      grid, cluster, smem_bytes,
      [&] {
        if (T != 0) {
          META;
          META;
          META;
          return;
        }
        uint8_t* const base = dyn_base();
        const uint32_t me = block_num();
        const size_t last = smem_bytes - 1;
        base[0] = byte_pattern(me, 1);
        base[last] = byte_pattern(me, 2);
        static_buf[0] = byte_pattern(me, 3);
        static_buf[kStaticBytes - 1] = byte_pattern(me, 4);
        META;

        const dim3 cidx = __clusterIdx(), cdim = __clusterDim();
        for (uint32_t r = 0; r < SIZE; ++r) {
          const uint32_t rx = r % cdim.x, ry = (r / cdim.x) % cdim.y, rz = r / (cdim.x * cdim.y);
          const uint32_t peer_bnum = (cidx.x * cdim.x + rx) + gridDim.x * ((cidx.y * cdim.y + ry) + gridDim.y * (cidx.z * cdim.z + rz));

          uint8_t* const p_first = at_rank(base, r);
          uint8_t* const p_last = at_rank(base + last, r);
          uint8_t* const s_first = at_rank(static_buf, r);
          uint8_t* const s_last = at_rank(static_buf + kStaticBytes - 1, r);

          for (uint8_t* p : {p_first, p_last, s_first, s_last}) {
            expect(__isClusterShared(p), "valid peer byte not recognized as cluster shared");
            expect(__isCtaShared(p) == (r == RANK), "wrong __isCtaShared for peer byte");
            expect(__cluster_query_shared_rank(p) == r, "wrong __cluster_query_shared_rank for peer byte");
          }
          const uint8_t want_init_first = smem_bytes == 1 ? byte_pattern(peer_bnum, 2) : byte_pattern(peer_bnum, 1);
          expect(*p_first == want_init_first, "first dynamic shared byte mismatch");
          expect(*p_last == byte_pattern(peer_bnum, 2), "last dynamic shared byte mismatch");
          expect(*s_first == byte_pattern(peer_bnum, 3), "first static shared byte mismatch");
          expect(*s_last == byte_pattern(peer_bnum, 4), "last static shared byte mismatch");

          // Multicast address parity with retained GB10 layout (16 MiB per rank, 0x400 dynamic base).
          const uint32_t mask = (1u << r);
          const uint2 m_first = __cluster_map_shared_multicast(p_first, mask);
          const uint2 m_last = __cluster_map_shared_multicast(p_last, mask);
          expect(m_first.x == r * (1u << 24) + 0x400u && m_first.y == mask, "first byte multicast encoding mismatch");
          expect(m_last.x == r * (1u << 24) + 0x400u + uint32_t(last) && m_last.y == mask, "last byte multicast encoding mismatch");
          expect(emu::cluster_multicast_target(m_first, r) == p_first, "first byte multicast target mismatch");
          expect(emu::cluster_multicast_target(m_last, r) == p_last, "last byte multicast target mismatch");
        }
        META;

        // Peer write to first and last valid bytes of next rank, then read back.
        const uint32_t next = (RANK + 1) % SIZE;
        const uint32_t prev = (RANK + SIZE - 1) % SIZE;
        *at_rank(base, next) = byte_pattern(RANK, 5);
        *at_rank(base + last, next) = byte_pattern(RANK, 6);
        *at_rank(static_buf, next) = byte_pattern(RANK, 7);
        *at_rank(static_buf + kStaticBytes - 1, next) = byte_pattern(RANK, 8);
        META;

        const uint8_t want_first = smem_bytes == 1 ? byte_pattern(prev, 6) : byte_pattern(prev, 5);
        expect(base[0] == want_first, "peer-written first dynamic byte mismatch");
        expect(base[last] == byte_pattern(prev, 6), "peer-written last dynamic byte mismatch");
        expect(static_buf[0] == byte_pattern(prev, 7), "peer-written first static byte mismatch");
        expect(static_buf[kStaticBytes - 1] == byte_pattern(prev, 8), "peer-written last static byte mismatch");
        checked[me] = csize;
      },
      non_portable);

  for (uint32_t v : checked) expect(v == csize, "not every block completed first/last byte check");
}

// 2. Rank round trips across multidimensional clusters matching retained GB10 geometries.
void check_multidim_round_trips(dim3 grid, dim3 cluster, size_t smem_bytes, bool non_portable = false) {
  const uint32_t total_blocks = grid.x * grid.y * grid.z;
  std::vector<uint32_t> visited(total_blocks, 0);

  launch_range(
      grid, cluster, smem_bytes,
      [&] {
        if (T != 0) {
          META;
          return;
        }
        const dim3 rel = __clusterRelativeBlockIdx(), cdim = __clusterDim();
        const uint32_t expected_rank = rel.x + cdim.x * (rel.y + cdim.y * rel.z);
        expect(RANK == expected_rank, "multidimensional rank does not match x-major order");

        uint8_t* const base = dyn_base();
        const size_t dyn_offsets[3] = {0, smem_bytes / 2, smem_bytes - 1};
        const size_t static_offsets[3] = {0, kStaticBytes / 2, kStaticBytes - 1};

        auto verify_ptr = [&](uint8_t* mine) {
          // Single-hop round trips: mine -> r -> RANK.
          for (uint32_t r = 0; r < SIZE; ++r) {
            uint8_t* const q = at_rank(mine, r);
            expect(__cluster_query_shared_rank(q) == r, "single-hop query rank mismatch");
            expect(__isClusterShared(q), "single-hop address not cluster shared");
            expect(__isCtaShared(q) == (r == RANK), "single-hop __isCtaShared mismatch");
            expect(at_rank(q, RANK) == mine, "single-hop round trip did not return original pointer");
          }
          // Full-cluster transitive cycle: RANK -> (RANK+1)%SIZE -> ... -> RANK.
          uint8_t* cur = mine;
          for (uint32_t step = 1; step <= SIZE; ++step) {
            const uint32_t target = (RANK + step) % SIZE;
            cur = at_rank(cur, target);
            expect(__cluster_query_shared_rank(cur) == target, "cycle query rank mismatch");
          }
          expect(cur == mine, "full-cluster cycle did not return original pointer");
        };

        for (size_t off : dyn_offsets) verify_ptr(base + off);
        for (size_t off : static_offsets) verify_ptr(static_buf + off);
        visited[block_num()] = 1;
        META;
      },
      non_portable);

  for (uint32_t v : visited) expect(v == 1, "not every block completed multidimensional round trip");
}
}  // namespace

int main() {
  // ---- First and last valid bytes across multiple shared-memory sizes ----
  for (size_t smem : {size_t(1), size_t(63), size_t(256), size_t(4096)}) {
    one("first and last valid bytes, 2x1x1 cluster, smem=" + std::to_string(smem), nullptr,
        [=] { check_first_and_last_bytes(dim3(4, 1, 1), dim3(2, 1, 1), smem); });
  }
  one("first and last valid bytes, 2x2x2 cluster, smem=256", nullptr,
      [] { check_first_and_last_bytes(dim3(4, 4, 2), dim3(2, 2, 2), 256); });
  one("first and last valid bytes, non-portable 3x4x1 cluster, smem=63", nullptr,
      [] { check_first_and_last_bytes(dim3(6, 4, 1), dim3(3, 4, 1), 63, true); });

  // ---- Multidimensional rank round trips matching retained GB10 geometries (tests/cluster/gb10.json) ----
  struct ShapeCase {
    const char* label;
    dim3 grid, cluster;
    bool non_portable;
  };
  const ShapeCase shapes[] = {
      {"4x6x2 by 2x3x1", dim3(4, 6, 2), dim3(2, 3, 1), false},
      {"4x4x2 by 2x2x2", dim3(4, 4, 2), dim3(2, 2, 2), false},
      {"3x2x2 by 1x2x2", dim3(3, 2, 2), dim3(1, 2, 2), false},
      {"3x1x8 by 1x1x4", dim3(3, 1, 8), dim3(1, 1, 4), false},
      {"6x4x1 by 3x4x1", dim3(6, 4, 1), dim3(3, 4, 1), true},
      {"10x3x2 by 5x1x2", dim3(10, 3, 2), dim3(5, 1, 2), true},
  };
  for (const ShapeCase& s : shapes) {
    one(std::string("multidim rank round trip ") + s.label, nullptr,
        [=] { check_multidim_round_trips(s.grid, s.cluster, 256, s.non_portable); });
  }

  // ---- Out-of-range predicates return false without aborting ----
  one("out-of-range addresses report false for __isClusterShared and __isCtaShared", nullptr, [] {
    launch_range(dim3(4, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) {
        uint8_t local_byte = 0;
        const void* bad[] = {
            nullptr,
            &global_byte,
            &local_byte,
            dyn_base() - 1,
            dyn_base() + 256 + kGuardBytes,
        };
        for (const void* p : bad) {
          expect(!__isClusterShared(p), "out-of-range address reported as cluster shared");
          expect(!__isCtaShared(p), "out-of-range address reported as CTA shared");
        }
      }
      META;
    });
  });

  // ---- Fail-closed rejection of invalid ranks ----
  const char kBadRank[] = "__cluster_map_shared_rank to a block that the cluster does not have";
  const char kBadMulticastRank[] = "a multicast to a block that the cluster does not have";
  for (uint32_t bad_rank : {uint32_t(8), uint32_t(9), UINT32_MAX}) {
    one("reject invalid rank " + std::to_string(bad_rank) + " in 2x2x2 cluster", kBadRank, [=] {
      launch_range(dim3(2, 2, 2), dim3(2, 2, 2), 256, [=] {
        if (T == 0) __cluster_map_shared_rank(dyn_base(), bad_rank);
      });
    });
  }
  one("reject invalid rank 12 in non-portable 3x4x1 cluster", kBadRank, [] {
    launch_range(
        dim3(3, 4, 1), dim3(3, 4, 1), 256,
        [] {
          if (T == 0) __cluster_map_shared_rank(dyn_base(), 12);
        },
        true);
  });
  one("reject multicast target rank == SIZE", kBadMulticastRank, [] {
    launch_range(dim3(2, 3, 1), dim3(2, 3, 1), 256, [] {
      if (T == 0) emu::cluster_multicast_target(__cluster_map_shared_multicast(dyn_base(), 1u), 6);
    });
  });
  one("reject multicast mask bit >= SIZE", kBadMulticastRank, [] {
    launch_range(dim3(2, 3, 1), dim3(2, 3, 1), 256, [] {
      if (T == 0) emu::cluster_multicast_target(__cluster_map_shared_multicast(dyn_base(), 1u << 6), 0);
    });
  });

  // ---- Fail-closed rejection of out-of-range addresses ----
  const char kOutMap[] = "__cluster_map_shared_rank of an address outside shared memory";
  const char kOutQuery[] = "__cluster_query_shared_rank of an address outside shared memory";
  const char kOutMcast[] = "__cluster_map_shared_multicast of an address outside shared memory";
  const char kOutTarget[] = "not an address of __cluster_map_shared_multicast";
  const char kPastWrite[] = "a write past the";

  one("reject map of byte before shared region (base - 1)", kOutMap, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) __cluster_map_shared_rank(dyn_base() - 1, 1);
    });
  });
  one("reject map of byte past shared region (base + cap)", kOutMap, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) __cluster_map_shared_rank(dyn_base() + 256 + kGuardBytes, 1);
    });
  });
  one("reject query of byte before shared region (base - 1)", kOutQuery, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) __cluster_query_shared_rank(dyn_base() - 1);
    });
  });
  one("reject query of byte past shared region (base + cap)", kOutQuery, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) __cluster_query_shared_rank(dyn_base() + 256 + kGuardBytes);
    });
  });
  one("reject multicast of byte past shared region (base + cap)", kOutMcast, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) __cluster_map_shared_multicast(dyn_base() + 256 + kGuardBytes, 3u);
    });
  });
  one("reject map of null pointer", kOutMap, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) __cluster_map_shared_rank(nullptr, 0);
    });
  });
  one("reject query of global address", kOutQuery, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) __cluster_query_shared_rank(&global_byte);
    });
  });
  one("reject multicast target one byte past dynamic smem (offset 0x400 + smem)", kOutTarget, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) emu::cluster_multicast_target(make_uint2(0x400u + 256u, 3u), 1);
    });
  });
  one("reject multicast target one byte before dynamic smem (offset 0x400 - 1)", kOutTarget, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      if (T == 0) emu::cluster_multicast_target(make_uint2(0x3FFu, 3u), 1);
    });
  });
  one("reject peer write to first guard byte past launch dynamic smem (base + smem)", kPastWrite, [] {
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 256, [] {
      META;
      if (RANK == 1 && T == 0) at_rank(dyn_base(), 0)[256] = 0x77;
      META;
    });
  });

  // ---- Deliberate fault control: a mutated last valid byte must fail ----
  one("control: mutated last valid byte is detected", nullptr, [] {
    bool caught = false;
    launch_range(dim3(2, 1, 1), dim3(2, 1, 1), 63, [&] {
      if (T != 0) {
        META;
        META;
        return;
      }
      uint8_t* const base = dyn_base();
      base[62] = byte_pattern(block_num(), 2);
      META;
      const uint8_t got = *at_rank(base + 62, 1 - RANK);
      const uint8_t corrupted = static_cast<uint8_t>(got ^ 1u);
      if (corrupted != byte_pattern(1 - RANK, 2)) caught = true;
      META;
    });
    expect(caught, "corrupted last valid byte was not detected");
  });

  return told();
}
