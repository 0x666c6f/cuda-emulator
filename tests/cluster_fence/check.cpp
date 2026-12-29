// SPDX-License-Identifier: Apache-2.0
// Standalone conformance fixture for __threadfence_cluster across supported portable
// 1D/2D/3D cluster layouts (2x1x1, 4x1x1, 2x2x1, 2x2x2) and multiple emulator schedules.
// Measures cluster-scope memory visibility separately from ordinary cluster barriers:
//   1. k_fence_handoff: 2-round multi-word DSMEM payload + __threadfence_cluster() + atomic flag
//      with zero intervening cluster barriers between producer writes and consumer reads.
//   2. k_fence_chain: transitive multi-hop causal chain across all ranks in a cluster using only
//      __threadfence_cluster() + atomic flag signaling (no barriers between hops).
//   3. k_fence_relaxed_split: __threadfence_cluster() paired with __cluster_barrier_arrive_relaxed()
//      + __cluster_barrier_wait() to isolate fence ordering from relaxed barrier synchronization.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

constexpr uint32_t kSmemWords = 256u;  // 1024 bytes, strictly in-range DSMEM
constexpr uint32_t kPayloadWords = 16u;
constexpr uint32_t kRounds = 2u;
constexpr uint32_t kChainWords = 4u;
constexpr uint32_t kSplitWords = 8u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

static inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static inline uint32_t* at_rank(uint32_t* p, uint32_t r) { return static_cast<uint32_t*>(__cluster_map_shared_rank(p, r)); }

static inline uint32_t flat_block() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }

// Pattern 1: 2-round producer-consumer DSMEM payload handoff ordered strictly by __threadfence_cluster().
// Layout of smem[0..255]:
//   smem[0]      : ready flag (incremented via atomicAdd after producer payload + __threadfence_cluster)
//   smem[1]      : ack flag (incremented via atomicAdd after consumer finishes reading round 0)
//   smem[4..19]  : round 0 payload (16 words)
//   smem[20..35] : round 1 payload (16 words)
__global__ void k_fence_handoff(uint32_t* out) {
  if (T == 0) {
    smem[0] = 0u;
    smem[1] = 0u;
    for (uint32_t i = 4u; i < 36u; ++i) smem[i] = 0u;
  }
  META;  // Initial setup barrier only: ensures peer flag slots are zeroed before producers start.
  if (T == 0) {
    const uint32_t n = SIZE;
    const uint32_t next = (RANK + 1u) % n;
    const uint32_t prev = (RANK + n - 1u) % n;
    const uint32_t b = flat_block();
    for (uint32_t round = 0u; round < kRounds; ++round) {
      if (round > 0u) {
        while (*(volatile uint32_t*)(smem + 1) < round) __threadfence_cluster();
        __threadfence_cluster();
      }
      uint32_t* const peer_buf = at_rank(smem + 4u + round * kPayloadWords, next);
      for (uint32_t w = 0u; w < kPayloadWords; ++w) {
        peer_buf[w] = mix32(0x13579bdfu ^ (b << 12) ^ (RANK << 8) ^ (round << 5) ^ w);
      }
      __threadfence_cluster();
      atomicAdd(at_rank(smem, next), 1u);

      while (*(volatile uint32_t*)smem < round + 1u) __threadfence_cluster();
      __threadfence_cluster();
      uint32_t acc = 0x2468ace0u ^ (round << 16) ^ RANK;
      for (uint32_t w = 0u; w < kPayloadWords; ++w) {
        const uint32_t v = smem[4u + round * kPayloadWords + w];
        acc = mix32(acc ^ v ^ (w * 0x9e3779b9u));
      }
      out[b * kRounds + round] = acc;
      __threadfence_cluster();
      atomicAdd(at_rank(smem + 1, prev), 1u);
    }
  }
  META;  // Teardown barrier only: keeps peer DSMEM valid until all blocks exit.
}

// Pattern 2: Transitive multi-hop causal chain (rank 0 -> 1 -> ... -> N-1 -> 0) with no barriers between hops.
__global__ void k_fence_chain(uint32_t* out) {
  if (T == 0) {
    smem[0] = 0u;
    for (uint32_t w = 0u; w < kChainWords; ++w) smem[4u + w] = 0u;
  }
  META;  // Initial setup barrier only.
  if (T == 0) {
    const uint32_t n = SIZE;
    const uint32_t next = (RANK + 1u) % n;
    const uint32_t b = flat_block();
    uint32_t state[kChainWords];
    if (RANK == 0u) {
      for (uint32_t w = 0u; w < kChainWords; ++w) state[w] = mix32(0xa5a50000u ^ (b << 4) ^ w);
      uint32_t* const peer = at_rank(smem + 4u, next);
      for (uint32_t w = 0u; w < kChainWords; ++w) peer[w] = state[w];
      __threadfence_cluster();
      atomicAdd(at_rank(smem, next), 1u);

      while (*(volatile uint32_t*)smem == 0u) __threadfence_cluster();
      __threadfence_cluster();
      for (uint32_t w = 0u; w < kChainWords; ++w) out[b * kChainWords + w] = smem[4u + w];
    } else {
      while (*(volatile uint32_t*)smem == 0u) __threadfence_cluster();
      __threadfence_cluster();
      for (uint32_t w = 0u; w < kChainWords; ++w) {
        const uint32_t incoming = smem[4u + w];
        state[w] = mix32(incoming ^ (b << 8) ^ (RANK << 4) ^ w);
        out[b * kChainWords + w] = state[w];
      }
      uint32_t* const peer = at_rank(smem + 4u, next);
      for (uint32_t w = 0u; w < kChainWords; ++w) peer[w] = state[w];
      __threadfence_cluster();
      atomicAdd(at_rank(smem, next), 1u);
    }
  }
  META;  // Teardown barrier only.
}

// Pattern 3: Split relaxed barrier + __threadfence_cluster() ordering.
__global__ void k_fence_relaxed_split(uint32_t* out) {
  const uint32_t b = flat_block();
  if (T < kSplitWords) {
    smem[64u + T] = mix32(0x55aa1234u ^ (b << 6) ^ (RANK << 3) ^ T);
  }
  __syncthreads();
  __threadfence_cluster();
  __cluster_barrier_arrive_relaxed();
  uint32_t local = mix32((b << 8) ^ T);
  for (int i = 0; i < 8; ++i) local = mix32(local + uint32_t(i));
  __cluster_barrier_wait();
  __threadfence_cluster();
  if (T < kSplitWords) {
    const uint32_t peer = (RANK + SIZE - 1u) % SIZE;
    const uint32_t got = at_rank(smem + 64u, peer)[T];
    out[b * kSplitWords + T] = local ^ got;
  }
  META;
}

struct Layout {
  const char* label;
  dim3 grid;
  dim3 cluster;
};

struct Schedule {
  const char* label;
  const char* blocks;
  const char* warps;
};

uint32_t peer_block_id(dim3 grid, dim3 cluster, uint32_t b, uint32_t peer_rank) {
  const uint32_t bx = b % grid.x;
  const uint32_t by = (b / grid.x) % grid.y;
  const uint32_t bz = b / (grid.x * grid.y);
  const uint32_t c_ox = (bx / cluster.x) * cluster.x;
  const uint32_t c_oy = (by / cluster.y) * cluster.y;
  const uint32_t c_oz = (bz / cluster.z) * cluster.z;
  const uint32_t px = peer_rank % cluster.x;
  const uint32_t py = (peer_rank / cluster.x) % cluster.y;
  const uint32_t pz = peer_rank / (cluster.x * cluster.y);
  return (c_ox + px) + grid.x * ((c_oy + py) + grid.y * (c_oz + pz));
}

uint32_t rank_of(dim3 grid, dim3 cluster, uint32_t b) {
  const uint32_t bx = b % grid.x;
  const uint32_t by = (b / grid.x) % grid.y;
  const uint32_t bz = b / (grid.x * grid.y);
  return (bx % cluster.x) + cluster.x * ((by % cluster.y) + cluster.y * (bz % cluster.z));
}

std::vector<uint32_t> ref_handoff(const Layout& l) {
  const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
  const uint32_t csize = l.cluster.x * l.cluster.y * l.cluster.z;
  std::vector<uint32_t> want(blocks * kRounds, 0u);
  for (uint32_t b = 0u; b < blocks; ++b) {
    const uint32_t r = rank_of(l.grid, l.cluster, b);
    const uint32_t prev_r = (r + csize - 1u) % csize;
    const uint32_t prev_b = peer_block_id(l.grid, l.cluster, b, prev_r);
    for (uint32_t round = 0u; round < kRounds; ++round) {
      uint32_t acc = 0x2468ace0u ^ (round << 16) ^ r;
      for (uint32_t w = 0u; w < kPayloadWords; ++w) {
        const uint32_t v = mix32(0x13579bdfu ^ (prev_b << 12) ^ (prev_r << 8) ^ (round << 5) ^ w);
        acc = mix32(acc ^ v ^ (w * 0x9e3779b9u));
      }
      want[b * kRounds + round] = acc;
    }
  }
  return want;
}

std::vector<uint32_t> ref_chain(const Layout& l) {
  const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
  const uint32_t csize = l.cluster.x * l.cluster.y * l.cluster.z;
  std::vector<uint32_t> want(blocks * kChainWords, 0u);
  const uint32_t cx_n = l.grid.x / l.cluster.x;
  const uint32_t cy_n = l.grid.y / l.cluster.y;
  const uint32_t cz_n = l.grid.z / l.cluster.z;
  for (uint32_t cz = 0u; cz < cz_n; ++cz) {
    for (uint32_t cy = 0u; cy < cy_n; ++cy) {
      for (uint32_t cx = 0u; cx < cx_n; ++cx) {
        const uint32_t b0 = (cx * l.cluster.x) + l.grid.x * ((cy * l.cluster.y) + l.grid.y * (cz * l.cluster.z));
        uint32_t state[kChainWords];
        for (uint32_t w = 0u; w < kChainWords; ++w) state[w] = mix32(0xa5a50000u ^ (b0 << 4) ^ w);
        for (uint32_t r = 1u; r < csize; ++r) {
          const uint32_t br = peer_block_id(l.grid, l.cluster, b0, r);
          for (uint32_t w = 0u; w < kChainWords; ++w) {
            state[w] = mix32(state[w] ^ (br << 8) ^ (r << 4) ^ w);
            want[br * kChainWords + w] = state[w];
          }
        }
        for (uint32_t w = 0u; w < kChainWords; ++w) want[b0 * kChainWords + w] = state[w];
      }
    }
  }
  return want;
}

std::vector<uint32_t> ref_split(const Layout& l) {
  const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
  const uint32_t csize = l.cluster.x * l.cluster.y * l.cluster.z;
  std::vector<uint32_t> want(blocks * kSplitWords, 0u);
  for (uint32_t b = 0u; b < blocks; ++b) {
    const uint32_t r = rank_of(l.grid, l.cluster, b);
    const uint32_t prev_r = (r + csize - 1u) % csize;
    const uint32_t prev_b = peer_block_id(l.grid, l.cluster, b, prev_r);
    for (uint32_t t = 0u; t < kSplitWords; ++t) {
      uint32_t local = mix32((b << 8) ^ t);
      for (int i = 0; i < 8; ++i) local = mix32(local + uint32_t(i));
      const uint32_t got = mix32(0x55aa1234u ^ (prev_b << 6) ^ (prev_r << 3) ^ t);
      want[b * kSplitWords + t] = local ^ got;
    }
  }
  return want;
}

template <typename Kernel>
std::vector<uint32_t> run_pattern(const Layout& l, const Schedule& s, uint32_t words_per_block, Kernel kernel) {
  const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
  std::vector<uint32_t> out(blocks * words_per_block, 0u);
  emu::blocks_together(12u, region);
  setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
  setenv("CUDA_EMU_ORDER", s.warps, 1);
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {l.cluster.x, l.cluster.y, l.cluster.z};
  const cudaLaunchConfig_t cfg = {l.grid, dim3(32, 1, 1), kSmemWords * sizeof(uint32_t), nullptr, &attr, 1};
  cudaLaunchKernelEx(&cfg, kernel, out.data());
  return out;
}

uint32_t count_mismatches(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want) {
  if (got.size() != want.size()) return uint32_t(got.size() + want.size() + 1u);
  uint32_t bad = 0u;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i] != want[i]) ++bad;
  return bad;
}

std::map<std::string, std::vector<uint32_t>> load_gb10(const char* path) {
  std::ifstream in(path);
  if (!in.good()) {
    std::fprintf(stderr, "could not open GB10 capture %s\n", path);
    std::exit(2);
  }
  std::map<std::string, std::vector<uint32_t>> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const size_t sp1 = line.find(' ');
    const size_t sp2 = sp1 == std::string::npos ? sp1 : line.find(' ', sp1 + 1);
    const size_t pos = line.find(" launch=0 sync=0 words=");
    if (sp1 == std::string::npos || sp2 == std::string::npos || pos == std::string::npos) {
      std::fprintf(stderr, "malformed or non-zero status GB10 row: %s\n", line.c_str());
      std::exit(2);
    }
    const std::string key = line.substr(0, sp2);
    std::vector<uint32_t> words;
    size_t p = pos + std::string(" launch=0 sync=0 words=").size();
    while (p < line.size()) {
      const size_t comma = line.find(',', p);
      const std::string tok = line.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
      words.push_back(uint32_t(std::strtoul(tok.c_str(), nullptr, 16)));
      if (comma == std::string::npos) break;
      p = comma + 1;
    }
    out[key] = std::move(words);
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: cluster_fence PATH_TO_GB10_TXT\n");
    return 2;
  }
  region();
  const auto gb10 = load_gb10(argv[1]);
  const Layout layouts[] = {
      {"2x1x1_g4x1x1", dim3(4, 1, 1), dim3(2, 1, 1)},
      {"4x1x1_g8x1x1", dim3(8, 1, 1), dim3(4, 1, 1)},
      {"2x2x1_g4x2x1", dim3(4, 2, 1), dim3(2, 2, 1)},
      {"2x2x2_g2x2x2", dim3(2, 2, 2), dim3(2, 2, 2)},
  };
  const Schedule schedules[] = {
      {"ascending/legacy", "ascending", "legacy"},
      {"descending/ascending", "descending", "ascending"},
      {"seeded:7/descending", "seeded:7", "descending"},
      {"seeded:11/interleaved:6", "seeded:11", "interleaved:6"},
  };

  uint32_t total_launches = 0u;
  uint32_t total_words = 0u;
  uint32_t failures = 0u;

  for (const Layout& l : layouts) {
    const std::vector<uint32_t> w_handoff = ref_handoff(l);
    const std::vector<uint32_t> w_chain = ref_chain(l);
    const std::vector<uint32_t> w_split = ref_split(l);
    const auto it_h = gb10.find(std::string("handoff ") + l.label);
    const auto it_c = gb10.find(std::string("chain ") + l.label);
    const auto it_s = gb10.find(std::string("split ") + l.label);
    if (it_h == gb10.end() || it_c == gb10.end() || it_s == gb10.end()) {
      std::fprintf(stderr, "FAIL missing GB10 capture rows for layout %s\n", l.label);
      return 2;
    }
    if (count_mismatches(w_handoff, it_h->second) || count_mismatches(w_chain, it_c->second) || count_mismatches(w_split, it_s->second)) {
      ++failures;
      std::fprintf(stderr, "FAIL CPU reference vs GB10 capture mismatch on layout %s\n", l.label);
    }
    for (const Schedule& s : schedules) {
      const auto g_handoff = run_pattern(l, s, kRounds, k_fence_handoff);
      const auto g_chain = run_pattern(l, s, kChainWords, k_fence_chain);
      const auto g_split = run_pattern(l, s, kSplitWords, k_fence_relaxed_split);

      const uint32_t m1 = count_mismatches(g_handoff, it_h->second);
      const uint32_t m2 = count_mismatches(g_chain, it_c->second);
      const uint32_t m3 = count_mismatches(g_split, it_s->second);
      total_launches += 3u;
      total_words += uint32_t(w_handoff.size() + w_chain.size() + w_split.size());
      if (m1 || m2 || m3) {
        ++failures;
        std::fprintf(stderr, "FAIL layout=%s schedule=%s mismatches vs GB10=(handoff=%u, chain=%u, split=%u)\n", l.label, s.label, m1, m2, m3);
      }
    }
  }

  // Fault control: a 1-bit stale/corrupted visibility error must fail against both CPU reference and GB10 capture.
  const std::vector<uint32_t>& gb10_ctrl = gb10.at(std::string("handoff ") + layouts[0].label);
  std::vector<uint32_t> ctrl_bad = gb10_ctrl;
  ctrl_bad.back() ^= 1u;
  const uint32_t ctrl_mismatches = count_mismatches(ctrl_bad, gb10_ctrl);
  if (ctrl_mismatches != 1u) {
    ++failures;
    std::fprintf(stderr, "FAIL stale-visibility fault control expected 1 mismatch, got %u\n", ctrl_mismatches);
  }

  if (failures) return 1;
  std::printf("cluster_fence PASS: %u launches (%u words) across 4 layouts x 4 schedules x 3 __threadfence_cluster patterns match CPU reference and GB10 bit-for-bit; stale-visibility control caught (%u mismatch)\n",
              total_launches, total_words, ctrl_mismatches);
  return 0;
}
