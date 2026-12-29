// SPDX-License-Identifier: Apache-2.0
// Isolated CPU checks for __cluster_dims__: unchanged COV3 probe 12 source,
// declared geometry handoff to cudaLaunchKernelEx, and lane 13's fixed-width
// GB10 replay (tests/cluster_occupancy/gb10.txt) for matching geometry and rejected overrides.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../atomics_fence/cases.h"
#include "tu_kernels.h"

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

void expect(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", what);
  _exit(1);
}

// Exact unchanged source of COV3 gap probe 12 (12_cluster_dims.cu):
__global__ __cluster_dims__(2, 1, 1) void k_probe12(unsigned* o) { o[blockIdx.x] = __clusterSizeInBlocks(); }

// Placement between return type and name, matching tests/cluster_occupancy/probe.cpp:
__global__ void __cluster_dims__(2, 1, 1) k_fixed(unsigned* out_size, unsigned* out_dim_x, unsigned* out_spec) {
  if (T == 0) {
    out_size[blockIdx.x] = __clusterSizeInBlocks();
    out_dim_x[blockIdx.x] = __clusterDim().x;
    out_spec[blockIdx.x] = __clusterDimIsSpecified();
  }
  META;
}

// 1-arg, 2-arg, and 3D __cluster_dims__ forms:
__global__ __cluster_dims__(4) void k_1arg(unsigned* out) {
  if (T == 0) out[blockIdx.x] = __clusterSizeInBlocks() * 100u + __clusterDim().x * 10u + __clusterDim().y;
  META;
}
__global__ __cluster_dims__(2, 3) void k_2arg(unsigned* out) {
  const uint32_t b = blockIdx.x + gridDim.x * blockIdx.y;
  if (T == 0) out[b] = __clusterSizeInBlocks() * 100u + __clusterDim().x * 10u + __clusterDim().y;
  META;
}
__global__ __cluster_dims__(2, 2, 2) void k_3d(unsigned* out) {
  const uint32_t b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (T == 0) smem[0] = b + 1u;
  META;
  if (T == 0) {
    const uint32_t peer = (RANK + 1u) % SIZE;
    const uint32_t got = *static_cast<uint32_t*>(__cluster_map_shared_rank(smem, peer));
    out[b] = (__clusterSizeInBlocks() << 16) | (got & 0xFFFFu);
  }
  META;
}
__global__ __cluster_dims__(0, 1, 1) void k_zero_dim() {}
__global__ void k_regular(unsigned* out) {
  if (T == 0) out[blockIdx.x] = __clusterSizeInBlocks() * 10u + (__clusterDimIsSpecified() ? 1u : 0u);
  META;
}

struct FixedRow {
  std::string label;
  int width = -1, threads = 32, grid = 2, launch_status = 0;
};

std::vector<FixedRow> load_fixed_rows(const char* path) {
  std::ifstream in(path);
  expect(in.good(), "could not open tests/cluster_occupancy/gb10.txt");
  std::vector<FixedRow> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("case fixed ", 0) != 0 && line.rfind("case fixed-after ", 0) != 0) continue;
    FixedRow r;
    int mode = 0, smem_b = 0, p1 = 0, p2 = 0, p3 = 0, a1 = 0, a2 = 0, a3 = 0, l2 = 0, sync = 0;
    char lbl[32] = {};
    const int n = std::sscanf(line.c_str(),
                              "case %31s width=%d mode=%d threads=%d grid=%d smem=%d potential=%d,%d,%d active=%d,%d,%d launch=%d,%d sync=%d",
                              lbl, &r.width, &mode, &r.threads, &r.grid, &smem_b, &p1, &p2, &p3, &a1, &a2, &a3, &r.launch_status, &l2, &sync);
    expect(n == 15, "unexpected format in tests/cluster_occupancy/gb10.txt");
    r.label = lbl;
    rows.push_back(r);
  }
  expect(rows.size() == 12, "expected 12 fixed/fixed-after rows in gb10.txt");
  return rows;
}
}  // namespace

int main(int argc, char** argv) {
  expect(argc == 2, "usage: cluster_dims PATH_TO_CLUSTER_OCCUPANCY_GB10_TXT");
  region();

  // 1. Unchanged COV3 gap probe 12 hands off (2, 1, 1) without any launch attribute.
  one("COV3 probe 12 unchanged __cluster_dims__(2,1,1) launch", nullptr, [] {
    dim3 declared{};
    expect(emu::declared_cluster_dims(reinterpret_cast<const void*>(k_probe12), declared), "probe 12 dims not discovered");
    expect(declared.x == 2 && declared.y == 1 && declared.z == 1, "probe 12 dims != (2,1,1)");
    std::vector<unsigned> out(6, 0);
    emu::blocks_together(4, region);
    const cudaLaunchConfig_t cfg = {dim3(6, 1, 1), dim3(32, 1, 1), 0, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg, k_probe12, out.data());
    for (unsigned v : out) expect(v == 2u, "probe 12 did not see cluster size 2");
  });

  // 2. 1-arg, 2-arg, and 3D __cluster_dims__ forms (including DSMEM exchange in 2x2x2).
  one("1-arg __cluster_dims__(4) handoff", nullptr, [] {
    std::vector<unsigned> out(8, 0);
    emu::blocks_together(4, region);
    const cudaLaunchConfig_t cfg = {dim3(8, 1, 1), dim3(32, 1, 1), 0, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg, k_1arg, out.data());
    for (unsigned v : out) expect(v == 441u, "1-arg __cluster_dims__(4) mismatch");
  });
  one("2-arg __cluster_dims__(2, 3) handoff", nullptr, [] {
    std::vector<unsigned> out(24, 0);
    emu::blocks_together(6, region);
    const cudaLaunchConfig_t cfg = {dim3(4, 6, 1), dim3(32, 1, 1), 0, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg, k_2arg, out.data());
    for (unsigned v : out) expect(v == 623u, "2-arg __cluster_dims__(2, 3) mismatch");
  });
  one("3D __cluster_dims__(2, 2, 2) handoff with DSMEM exchange", nullptr, [] {
    std::vector<unsigned> out(16, 0);
    emu::blocks_together(8, region);
    const cudaLaunchConfig_t cfg = {dim3(4, 2, 2), dim3(32, 1, 1), 64, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg, k_3d, out.data());
    for (uint32_t b = 0; b < 16; ++b) {
      expect((out[b] >> 16) == 8u, "3D __cluster_dims__(2,2,2) size != 8");
      expect((out[b] & 0xFFFFu) >= 1u && (out[b] & 0xFFFFu) <= 16u, "3D DSMEM peer block out of range");
    }
  });

  // 3. Reuse lane 13's fixed-width GB10 replay (12 rows: fixed and fixed-after, width in {-1, 0, 1, 2, 3, 4}).
  const std::vector<FixedRow> rows = load_fixed_rows(argv[1]);
  const char kMismatch[] = "cluster dimension does not match the kernel's __cluster_dims__";
  int accepted = 0, rejected = 0;
  for (const FixedRow& r : rows) {
    const bool expect_ok = r.launch_status == 0;
    if (expect_ok) ++accepted;
    else ++rejected;
    one("lane 13 replay " + r.label + " width=" + std::to_string(r.width) + " grid=" + std::to_string(r.grid),
        expect_ok ? nullptr : kMismatch, [=] {
          std::vector<unsigned> sizes(size_t(r.grid), 0), xs(size_t(r.grid), 0), specs(size_t(r.grid), 0);
          emu::blocks_together(4, region);
          cudaLaunchAttribute at[1] = {};
          unsigned nattrs = 0;
          if (r.width >= 0) {
            at[0].id = cudaLaunchAttributeClusterDimension;
            at[0].val.clusterDim = {unsigned(r.width), 1u, 1u};
            nattrs = 1;
          }
          const cudaLaunchConfig_t cfg = {dim3(unsigned(r.grid), 1, 1), dim3(unsigned(r.threads), 1, 1), 0, nullptr, nattrs ? at : nullptr, nattrs};
          cudaLaunchKernelEx(&cfg, k_fixed, sizes.data(), xs.data(), specs.data());
          for (int i = 0; i < r.grid; ++i) {
            expect(sizes[size_t(i)] == 2u, "fixed cluster size != 2");
            expect(xs[size_t(i)] == 2u, "fixed clusterDim.x != 2");
            expect(specs[size_t(i)] == 1u, "fixed clusterDimIsSpecified != 1");
          }
        });
  }
  expect(accepted == 4 && rejected == 8, "expected 4 accepted and 8 rejected fixed-width replay cases");

  // 4. Additional edge cases: non-divisible grid, zero declared dim, and unconstrained regular kernel.
  one("fixed __cluster_dims__(2,1,1) rejects non-divisible grid=3", "the dimensions of a cluster do not divide those of the grid", [] {
    std::vector<unsigned> a(3), b(3), c(3);
    emu::blocks_together(4, region);
    const cudaLaunchConfig_t cfg = {dim3(3, 1, 1), dim3(32, 1, 1), 0, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg, k_fixed, a.data(), b.data(), c.data());
  });
  one("declared __cluster_dims__(0,1,1) fails closed", "a cluster without blocks in one dimension", [] {
    emu::blocks_together(4, region);
    const cudaLaunchConfig_t cfg = {dim3(2, 1, 1), dim3(32, 1, 1), 0, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg, k_zero_dim);
  });
  one("regular kernel without __cluster_dims__ remains unconstrained", nullptr, [] {
    dim3 declared{};
    expect(!emu::declared_cluster_dims(reinterpret_cast<const void*>(k_regular), declared), "regular kernel falsely reported __cluster_dims__");
    std::vector<unsigned> out(4, 0);
    emu::blocks_together(4, region);
    const cudaLaunchConfig_t cfg0 = {dim3(4, 1, 1), dim3(32, 1, 1), 0, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg0, k_regular, out.data());
    for (unsigned v : out) expect(v == 10u, "regular kernel without cluster attr should have size=1, spec=0");
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {4u, 1u, 1u};
    const cudaLaunchConfig_t cfg4 = {dim3(4, 1, 1), dim3(32, 1, 1), 0, nullptr, at, 1};
    cudaLaunchKernelEx(&cfg4, k_regular, out.data());
    for (unsigned v : out) expect(v == 41u, "regular kernel with cluster attr 4 should have size=4, spec=1");
  });

  // 5. Separate translation units: three differently annotated kernels + one unannotated control.
  struct TuSpec {
    const char* label;
    ClusterKernel fn;
    dim3 grid;
    dim3 dims;
    bool annotated;
  };
  const TuSpec tu_specs[] = {
      {"tu_a 2x1x1", tu_kernel_2x1x1(), dim3(4, 1, 1), dim3(2, 1, 1), true},
      {"tu_b 2x2x1", tu_kernel_2x2x1(), dim3(4, 2, 1), dim3(2, 2, 1), true},
      {"tu_c 1x2x2", tu_kernel_1x2x2(), dim3(2, 2, 2), dim3(1, 2, 2), true},
      {"tu_control unannotated", tu_kernel_plain(), dim3(4, 1, 1), dim3(1, 1, 1), false},
  };
  auto encode = [](dim3 d, bool spec) { return (d.x << 20) | (d.y << 12) | (d.z << 4) | (spec ? 1u : 0u); };
  auto check_tu = [&](const TuSpec& s) -> bool {
    dim3 got{};
    const bool has = emu::declared_cluster_dims(reinterpret_cast<const void*>(s.fn), got);
    if (has != s.annotated) return false;
    if (has && (got.x != s.dims.x || got.y != s.dims.y || got.z != s.dims.z)) return false;
    const uint32_t blocks = s.grid.x * s.grid.y * s.grid.z;
    std::vector<unsigned> out(blocks, 0);
    emu::blocks_together(4, region);
    const cudaLaunchConfig_t cfg = {s.grid, dim3(32, 1, 1), 0, nullptr, nullptr, 0};
    cudaLaunchKernelEx(&cfg, s.fn, out.data());
    const unsigned want = encode(s.dims, s.annotated);
    for (unsigned v : out)
      if (v != want) return false;
    return true;
  };
  for (const TuSpec& s : tu_specs) {
    one(std::string("separate TU ") + s.label, nullptr, [=] { expect(check_tu(s), "separate TU kernel did not get its own dimensions"); });
  }
  one("separate TU unannotated control accepts explicit 2x2x1 cluster", nullptr, [&] {
    std::vector<unsigned> out(8, 0);
    emu::blocks_together(4, region);
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {2u, 2u, 1u};
    const cudaLaunchConfig_t cfg = {dim3(4, 2, 1), dim3(32, 1, 1), 0, nullptr, at, 1};
    cudaLaunchKernelEx(&cfg, tu_kernel_plain(), out.data());
    for (unsigned v : out) expect(v == encode(dim3(2, 2, 1), true), "unannotated control failed explicit 2x2x1 launch");
  });
  // Deliberately swapped associations: launching each annotated TU kernel with another's declared dims must fail closed.
  one("swapped association: tu_a launched with tu_b dims (2x2x1)", kMismatch, [] {
    std::vector<unsigned> out(8, 0);
    emu::blocks_together(4, region);
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {2u, 2u, 1u};
    const cudaLaunchConfig_t cfg = {dim3(4, 2, 1), dim3(32, 1, 1), 0, nullptr, at, 1};
    cudaLaunchKernelEx(&cfg, tu_kernel_2x1x1(), out.data());
  });
  one("swapped association: tu_b launched with tu_c dims (1x2x2)", kMismatch, [] {
    std::vector<unsigned> out(8, 0);
    emu::blocks_together(4, region);
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {1u, 2u, 2u};
    const cudaLaunchConfig_t cfg = {dim3(2, 2, 2), dim3(32, 1, 1), 0, nullptr, at, 1};
    cudaLaunchKernelEx(&cfg, tu_kernel_2x2x1(), out.data());
  });
  one("swapped association: tu_c launched with tu_a dims (2x1x1)", kMismatch, [] {
    std::vector<unsigned> out(8, 0);
    emu::blocks_together(4, region);
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim = {2u, 1u, 1u};
    const cudaLaunchConfig_t cfg = {dim3(4, 2, 1), dim3(32, 1, 1), 0, nullptr, at, 1};
    cudaLaunchKernelEx(&cfg, tu_kernel_1x2x2(), out.data());
  });
  // Self-check control: swapping the expected-dimensions association between tu_a and tu_b must be detected.
  one("control: swapped expected-dimension table between separate TUs is caught", nullptr, [&] {
    TuSpec swapped = tu_specs[0];
    swapped.dims = tu_specs[1].dims;  // deliberately swap tu_b's (2,2,1) onto tu_a
    expect(!check_tu(swapped), "swapped TU dimension association was not caught");
  });

  return told();
}
