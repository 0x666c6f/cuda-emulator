// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated comparison of __cluster_dims__ TU metadata (1-arg 4x1x1, 2-arg
// 2x3x1, 3-arg 2x2x2, plus unqualified plain control) against observed in-kernel dimensions,
// relative block coordinates, ranks, and __cluster_query_shared_rank across 4 schedules, with
// wrong-axis and stale-metadata controls and retained GB10 evidence cross-checks.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "tu_kernels.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

bool file_contains(const std::string& path, const std::string& needle) {
  std::ifstream in(path);
  if (!in) return false;
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return text.find(needle) != std::string::npos;
}

struct TuCase {
  const char* label;
  TuKernel kernel;
  dim3 grid;
  bool expect_declared;
  dim3 expect_dims;
};

uint32_t check_observed(const TuCase& tc, const std::vector<uint32_t>& out, int wrong_axis_mode, dim3 override_dims, bool use_override) {
  const dim3 d = use_override ? override_dims : (tc.expect_declared ? tc.expect_dims : dim3(1u, 1u, 1u));
  const uint32_t expected_size = d.x * d.y * d.z;
  const uint32_t expected_spec = (use_override || tc.expect_declared) ? 1u : 0u;
  uint32_t mismatches = 0u;
  for (uint32_t bz = 0; bz < tc.grid.z; ++bz) {
    for (uint32_t by = 0; by < tc.grid.y; ++by) {
      for (uint32_t bx = 0; bx < tc.grid.x; ++bx) {
        const uint32_t b = bx + tc.grid.x * (by + tc.grid.y * bz);
        const uint32_t* o = out.data() + b * kWordsPerBlock;
        const uint32_t rx = bx % d.x;
        const uint32_t ry = by % d.y;
        const uint32_t rz = bz % d.z;
        uint32_t expected_rank = rx + d.x * (ry + d.y * rz);
        if (wrong_axis_mode == 1) expected_rank = ry + d.y * (rx + d.x * rz);  // y-major wrong-axis
        if (wrong_axis_mode == 2) expected_rank = rz + d.z * (ry + d.y * rx);  // z-major wrong-axis
        const uint32_t expected_rel = rx | (ry << 8) | (rz << 16);
        if (o[0] != d.x) ++mismatches;
        if (o[1] != d.y) ++mismatches;
        if (o[2] != d.z) ++mismatches;
        if (o[3] != expected_spec) ++mismatches;
        if (o[4] != expected_size) ++mismatches;
        if (o[5] != expected_rel) ++mismatches;
        if (o[6] != expected_rank) ++mismatches;
        if (o[7] != expected_rank) ++mismatches;
      }
    }
  }
  return mismatches;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s <cluster_geometry_fixed_gb10.txt> <cluster_gb10.json>\n", argv[0]);
    return 2;
  }
  const std::string fixed_gb10 = argv[1];
  const std::string cluster_json = argv[2];

  // Cross-check retained GB10 evidence for no-attribute qualifier handoff and 2x3x1 / 2x2x2 shapes.
  if (!file_contains(fixed_gb10, "case ctrl_fixed2_grid4_noattr         blocks= 4 launch=0 last=0 sync=0 callbacks=4 cluster_size=2")) {
    std::fprintf(stderr, "FAIL missing retained GB10 no-attribute qualifier row in %s\n", fixed_gb10.c_str());
    return 2;
  }
  if (!file_contains(cluster_json, "\"place 4x6x2 by 2x3x1\": [") ||
      !file_contains(cluster_json, "\"place 4x4x2 by 2x2x2\": [")) {
    std::fprintf(stderr, "FAIL missing retained GB10 2x3x1/2x2x2 rows in %s\n", cluster_json.c_str());
    return 2;
  }

  const TuCase cases[] = {
      {"1-arg 4x1x1", tu_kernel_4x1x1(), dim3(8, 1, 1), true, dim3(4, 1, 1)},
      {"2-arg 2x3x1", tu_kernel_2x3x1(), dim3(4, 6, 1), true, dim3(2, 3, 1)},
      {"3-arg 2x2x2", tu_kernel_2x2x2(), dim3(4, 2, 2), true, dim3(2, 2, 2)},
      {"plain control", tu_kernel_plain(), dim3(4, 1, 1), false, dim3(1, 1, 1)},
  };

  // Verify cross-TU metadata registration directly before launch.
  for (const TuCase& tc : cases) {
    dim3 got(0u, 0u, 0u);
    const bool has_decl = emu::declared_cluster_dims(reinterpret_cast<const void*>(tc.kernel), got);
    if (has_decl != tc.expect_declared) {
      std::fprintf(stderr, "FAIL %s declared_cluster_dims=%d expected=%d\n",
                   tc.label, int(has_decl), int(tc.expect_declared));
      return 1;
    }
    if (tc.expect_declared && (got.x != tc.expect_dims.x || got.y != tc.expect_dims.y || got.z != tc.expect_dims.z)) {
      std::fprintf(stderr, "FAIL %s declared dims=%ux%ux%u expected=%ux%ux%u\n",
                   tc.label, got.x, got.y, got.z, tc.expect_dims.x, tc.expect_dims.y, tc.expect_dims.z);
      return 1;
    }
  }

  struct Sched {
    const char* blocks;
    const char* warps;
  };
  const Sched schedules[] = {
      {"ascending", "legacy"},
      {"descending", "ascending"},
      {"seeded:7", "descending"},
      {"seeded:11", "interleaved:6"},
  };

  uint32_t wrong_axis_2d = 0u;
  uint32_t wrong_axis_3d = 0u;
  uint32_t stale_meta_diffs = 0u;

  for (const Sched& s : schedules) {
    setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
    setenv("CUDA_EMU_WARP_ORDER", s.warps, 1);

    for (const TuCase& tc : cases) {
      const size_t blocks = size_t(tc.grid.x) * tc.grid.y * tc.grid.z;
      const uint32_t csize = tc.expect_declared ? (tc.expect_dims.x * tc.expect_dims.y * tc.expect_dims.z) : 1u;
      std::vector<uint32_t> out(blocks * kWordsPerBlock, 0u);
      region();
      emu::blocks_together(csize, region);
      const cudaLaunchConfig_t cfg = {tc.grid, dim3(32u, 1u, 1u), 64u, nullptr, nullptr, 0u};
      const int err = cudaLaunchKernelEx(&cfg, tc.kernel, out.data());
      if (err != 0) {
        std::fprintf(stderr, "FAIL %s under %s/%s launch returned %d\n", tc.label, s.blocks, s.warps, err);
        return 1;
      }
      const uint32_t bad = check_observed(tc, out, 0, dim3(1, 1, 1), false);
      if (bad != 0u) {
        std::fprintf(stderr, "FAIL %s under %s/%s had %u mismatches\n", tc.label, s.blocks, s.warps, bad);
        return 1;
      }
      if (tc.expect_dims.x == 2u && tc.expect_dims.y == 3u) {
        wrong_axis_2d = check_observed(tc, out, 1, dim3(1, 1, 1), false);
        if (wrong_axis_2d == 0u) {
          std::fprintf(stderr, "FAIL wrong-axis control on 2x3x1 was not detected\n");
          return 1;
        }
      }
      if (tc.expect_dims.x == 2u && tc.expect_dims.y == 2u && tc.expect_dims.z == 2u) {
        wrong_axis_3d = check_observed(tc, out, 2, dim3(1, 1, 1), false);
        if (wrong_axis_3d == 0u) {
          std::fprintf(stderr, "FAIL wrong-axis control on 2x2x2 was not detected\n");
          return 1;
        }
      }
      if (!tc.expect_declared) {
        // Stale-metadata control: comparing unqualified tu_plain against tu_1d's 4x1x1 metadata must fail.
        stale_meta_diffs = check_observed(tc, out, 0, dim3(4, 1, 1), true);
        if (stale_meta_diffs == 0u) {
          std::fprintf(stderr, "FAIL stale-metadata control on plain TU was not detected\n");
          return 1;
        }
      }
    }
  }

  std::printf("PASS cluster_qualifier_tu_installed: 4 TUs (4x1x1, 2x3x1, 2x2x2, plain) x 4 schedules match declared metadata; controls caught (wrong-axis 2D=%u 3D=%u, stale-meta=%u)\n",
              wrong_axis_2d, wrong_axis_3d, stale_meta_diffs);
  return 0;
}
