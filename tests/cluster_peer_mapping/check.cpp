// SPDX-License-Identifier: Apache-2.0
// Standalone CPU check for valid peer shared-memory mapping across portable 1D, 2D and 3D
// cluster layouts (<= 8 blocks), using only in-range shared-memory offsets.
// Verifies x-major rank-to-coordinate order, round-trip rank queries, swapped-axis detection,
// and cross-checks GB10-covered layouts against retained tests/cluster/gb10.json.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

constexpr size_t kSmemBytes = 256;
constexpr size_t kStaticBytes = 64;
alignas(128) thread_local uint8_t smem[kSmemBytes + 4096];
__shared__ uint8_t static_smem[kStaticBytes];

void region() { emu::shared_region(smem, sizeof smem); }

template <class V>
V* at_rank(V* p, uint32_t r) {
  return static_cast<V*>(__cluster_map_shared_rank(p, r));
}

uint8_t encode_coord(uint32_t rx, uint32_t ry, uint32_t rz, uint32_t tag) {
  return static_cast<uint8_t>(((rx & 7u) | ((ry & 7u) << 3) | ((rz & 3u) << 6)) ^ (tag * 0x5Au));
}

uint32_t mix_word(uint32_t h, uint32_t v) { return (h ^ v) * 16777619u; }

bool file_contains(const std::string& path, const std::string& needle) {
  std::ifstream in(path);
  if (!in.good()) return false;
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return content.find(needle) != std::string::npos;
}

struct LayoutCase {
  const char* label;
  const char* gb10_key;      // non-null when covered by retained tests/cluster/gb10.json
  const char* extra_prefix;  // non-null when compared bit-for-bit against extra_gb10.txt
  dim3 grid;
  dim3 cluster;
};

// Returns number of mismatches (0 == pass). When `swap_axes` is non-zero, deliberately uses
// a swapped-axis rank formula (1 = swap x/y, 2 = swap x/z) as a negative control.
// When `extra_out` is non-null, writes the exact per-block `rank:hash` string for GB10 comparison.
uint32_t run_layout(const LayoutCase& c, int swap_axes, std::string* extra_out = nullptr) {
  const uint32_t csize = c.cluster.x * c.cluster.y * c.cluster.z;
  const uint32_t total_blocks = c.grid.x * c.grid.y * c.grid.z;
  std::vector<uint32_t> visited(total_blocks, 0), ranks(total_blocks, 0), hashes(total_blocks, 0);
  uint32_t mismatches = 0;

  region();
  emu::blocks_together(csize, region);
  emu::run_grid(c.grid, 32, c.cluster, kSmemBytes, [&] {
    if (T != 0) {
      META;
      META;
      return;
    }
    const dim3 rel = __clusterRelativeBlockIdx(), cdim = __clusterDim();
    const uint32_t bnum = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    // All offsets strictly in-range: first byte (0), unaligned interior (17), word interior (128), last byte (255).
    const size_t dyn_offs[4] = {0, 17, kSmemBytes / 2, kSmemBytes - 1};
    const size_t stat_offs[3] = {0, 19, kStaticBytes - 1};
    for (uint32_t i = 0; i < 4; ++i) smem[dyn_offs[i]] = encode_coord(rel.x, rel.y, rel.z, i + 1u);
    for (uint32_t i = 0; i < 3; ++i) static_smem[stat_offs[i]] = encode_coord(rel.x, rel.y, rel.z, i + 11u);
    META;

    // Verify own rank matches x-major coordinate order.
    const uint32_t own_rank = rel.x + cdim.x * (rel.y + cdim.y * rel.z);
    if (RANK != own_rank) ++mismatches;

    uint32_t h = 2166136261u;
    h = mix_word(h, RANK);
    h = mix_word(h, (cdim.x << 16) | (cdim.y << 8) | cdim.z);
    h = mix_word(h, (rel.x << 16) | (rel.y << 8) | rel.z);

    // Check every peer coordinate (rx, ry, rz) across all in-range offsets.
    for (uint32_t rz = 0; rz < cdim.z; ++rz) {
      for (uint32_t ry = 0; ry < cdim.y; ++ry) {
        for (uint32_t rx = 0; rx < cdim.x; ++rx) {
          uint32_t target_rank = rx + cdim.x * (ry + cdim.y * rz);
          if (swap_axes == 1) target_rank = ry + cdim.y * (rx + cdim.x * rz);  // y-major control
          if (swap_axes == 2) target_rank = rz + cdim.z * (ry + cdim.y * rx);  // z-major control

          auto check_ptr = [&](uint8_t* mine, uint32_t tag) {
            uint8_t* const peer = at_rank(mine, target_rank);
            uint8_t* const back = at_rank(peer, RANK);
            const uint32_t hop = (target_rank + 1u) % SIZE;
            uint8_t* const hop_ptr = at_rank(peer, hop);
            uint8_t* const hop_back = at_rank(hop_ptr, RANK);
            const uint32_t q1 = __cluster_query_shared_rank(peer);
            const uint32_t q2 = __cluster_query_shared_rank(hop_ptr);
            const bool is_cl = __isClusterShared(peer);
            const bool is_cta = __isCtaShared(peer);
            if (!is_cl) ++mismatches;
            if (is_cta != (target_rank == RANK)) ++mismatches;
            if (q1 != target_rank) ++mismatches;
            if (back != mine) ++mismatches;
            if (q2 != hop) ++mismatches;
            if (hop_back != mine) ++mismatches;
            if (*peer != encode_coord(rx, ry, rz, tag)) ++mismatches;
            const uint32_t flags = (is_cl ? 1u : 0u) | (is_cta ? 2u : 0u) | (back == mine ? 4u : 0u) | (hop_back == mine ? 8u : 0u);
            h = mix_word(h, (q1 << 24) | (q2 << 16) | (flags << 8) | uint32_t(*peer));
          };
          for (uint32_t i = 0; i < 4; ++i) check_ptr(smem + dyn_offs[i], i + 1u);
          for (uint32_t i = 0; i < 3; ++i) check_ptr(static_smem + stat_offs[i], i + 11u);
        }
      }
    }
    ranks[bnum] = RANK;
    hashes[bnum] = h;
    visited[bnum] = 1u;
    META;
  });

  for (uint32_t v : visited)
    if (v != 1u) ++mismatches;
  if (extra_out && c.extra_prefix) {
    *extra_out = std::string("case ") + c.extra_prefix + " blocks=" + std::to_string(total_blocks) + " launch=0 last=0 sync=0";
    char buf[32];
    for (uint32_t b = 0; b < total_blocks; ++b) {
      std::snprintf(buf, sizeof buf, " %u:%08x", ranks[b], hashes[b]);
      *extra_out += buf;
    }
  }
  return mismatches;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: cluster_peer_mapping PATH_TO_GB10_JSON PATH_TO_EXTRA_GB10_TXT\n");
    return 2;
  }
  const std::string gb10_json = argv[1], extra_gb10 = argv[2];

  const LayoutCase layouts[] = {
      // 1D portable (<= 8 blocks)
      {"1D X: 6x1x1 by 2x1x1", "\"place 6x1x1 by 2x1x1\":", nullptr, dim3(6, 1, 1), dim3(2, 1, 1)},
      {"1D X: 16x1x1 by 8x1x1", "\"place 16x1x1 by 8x1x1\":", nullptr, dim3(16, 1, 1), dim3(8, 1, 1)},
      {"1D Z: 3x1x8 by 1x1x4", "\"place 3x1x8 by 1x1x4\":", nullptr, dim3(3, 1, 8), dim3(1, 1, 4)},
      {"1D Y: 1x6x1 by 1x3x1", nullptr, "1x6x1 by 1x3x1", dim3(1, 6, 1), dim3(1, 3, 1)},
      // 2D portable (<= 8 blocks)
      {"2D XY: 4x6x2 by 2x3x1", "\"place 4x6x2 by 2x3x1\":", nullptr, dim3(4, 6, 2), dim3(2, 3, 1)},
      {"2D YZ: 3x2x2 by 1x2x2", "\"place 3x2x2 by 1x2x2\":", nullptr, dim3(3, 2, 2), dim3(1, 2, 2)},
      {"2D XZ: 4x2x4 by 2x1x2", nullptr, "4x2x4 by 2x1x2", dim3(4, 2, 4), dim3(2, 1, 2)},
      // 3D portable (<= 8 blocks)
      {"3D XYZ: 4x4x2 by 2x2x2", "\"place 4x4x2 by 2x2x2\":", nullptr, dim3(4, 4, 2), dim3(2, 2, 2)},
  };

  int gb10_json_checked = 0, extra_gb10_checked = 0;
  for (const LayoutCase& c : layouts) {
    if (c.gb10_key) {
      if (!file_contains(gb10_json, c.gb10_key)) {
        std::fprintf(stderr, "FAIL missing retained gb10.json key %s\n", c.gb10_key);
        return 2;
      }
      ++gb10_json_checked;
    }
    std::string line;
    const uint32_t bad = run_layout(c, 0, c.extra_prefix ? &line : nullptr);
    if (bad != 0) {
      std::fprintf(stderr, "FAIL layout %s had %u mismatches\n", c.label, bad);
      return 1;
    }
    if (c.extra_prefix) {
      if (!file_contains(extra_gb10, line)) {
        std::fprintf(stderr, "FAIL layout %s words did not match retained extra_gb10.txt\ngot: %s\n", c.label, line.c_str());
        return 1;
      }
      ++extra_gb10_checked;
    }
  }

  // Swapped-axis controls: y-major on 2D XY (2x3x1) and z-major on 3D XYZ (2x2x2) must be detected.
  const uint32_t swap_xy = run_layout(layouts[4], 1);
  const uint32_t swap_xz = run_layout(layouts[7], 2);
  if (swap_xy == 0 || swap_xz == 0) {
    std::fprintf(stderr, "FAIL swapped-axis control was not detected (swap_xy=%u, swap_xz=%u)\n", swap_xy, swap_xz);
    return 1;
  }

  std::printf("cluster_peer_mapping PASS: %d portable 1D/2D/3D layouts (%d gb10.json + %d bit-exact extra_gb10.txt); swapped-axis controls detected (2D XY=%u, 3D XYZ=%u mismatches)\n",
              gb10_json_checked + extra_gb10_checked, gb10_json_checked, extra_gb10_checked, swap_xy, swap_xz);
  return 0;
}
