// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <stdio.h>
#include <vector>

namespace cg = cooperative_groups;
namespace {
constexpr unsigned threads = 64, words = 28;
#ifndef __CUDACC__
alignas(128) thread_local unsigned window[threads + 4096 / sizeof(unsigned)];
#endif

__device__ void xyz(unsigned* p, dim3 d) {
  p[0] = d.x;
  p[1] = d.y;
  p[2] = d.z;
}

__global__ void visit(unsigned* out) {
  extern __shared__ unsigned window[];
  const auto group = cg::this_cluster();
  const unsigned t = threadIdx.x;
  const unsigned b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const unsigned rank = group.block_rank();
  const unsigned next = (rank + 1) % group.num_blocks();
  unsigned* row = out + (b * threads + t) * words;
  xyz(row, group.block_index());
  xyz(row + 3, group.thread_index());
  xyz(row + 6, group.dim_blocks());
  xyz(row + 9, group.dim_threads());
  row[12] = rank;
  row[13] = group.thread_rank();
  row[14] = group.num_blocks();
  row[15] = group.num_threads();
  row[16] = group.size();
  row[17] = cg::thread_rank(group);
  row[18] = cg::group_size(group);
  cg::thread_group erased = group;
  row[19] = erased.get_type();
  row[20] = erased.thread_rank();
  row[21] = erased.size();

  // Every block publishes, then reads a different warp of its neighbour.
  window[t] = 0xa0000000u | (b << 8) | t;
  cg::sync(group);
  unsigned* peer = group.map_shared_rank(window, next);
  row[22] = group.query_shared_rank(window + t);
  row[23] = group.query_shared_rank(peer + t);
  row[24] = peer[t ^ 32];
  erased.sync();

  // The next block receives exactly one write to each of its words.
  peer[t ^ 63] = 0xb0000000u | (b << 8) | t;
  group.barrier_wait(group.barrier_arrive());
  row[25] = window[t];
  group.sync();
  window[t] = 0xc0000000u | (b << 8) | t;
  group.barrier_arrive();
  group.barrier_wait();
  row[26] = peer[t ^ 1];
  row[27] = group.query_shared_rank(group.map_shared_rank(peer + t, rank));
  group.sync();
}
}  // namespace

#ifdef __CUDACC__
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  fprintf(stderr, "%s sm_%d%d\n", prop.name, prop.major, prop.minor);
#else
using Group = cg::cluster_group;
static_assert(std::is_convertible_v<Group, cg::thread_group>);
static_assert(!std::is_default_constructible_v<Group>);
static_assert(std::is_same_v<decltype(&Group::map_shared_rank<const unsigned>),
                             const unsigned* (*)(const unsigned*, int)>);
static_assert(std::is_same_v<decltype(&Group::query_shared_rank), unsigned (*)(const void*)>);
static_assert(std::is_same_v<decltype(&Group::thread_rank), unsigned (*)()>);
static_assert(std::is_same_v<decltype(&Group::dim_threads), dim3 (*)()>);
static_assert(std::is_same_v<decltype(&Group::barrier_arrive), Group::arrival_token (*)()>);

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  const auto region = [] { emu::shared_region(window, sizeof window); };
  region();
  emu::B.rng = strtoull(argv[2], nullptr, 10);
  emu::blocks_together(unsigned(atoi(argv[1])), region);
  if (argc == 4) {
    emu::run_grid(2, threads, dim3(2), threads * sizeof(unsigned), [&] {
      const auto g = cg::this_cluster();
      if (!strcmp(argv[3], "tile")) (void)cg::tiled_partition(g, 8);
      if (!strcmp(argv[3], "erased")) (void)cg::tiled_partition(cg::thread_group(g), 8);
      if (!strcmp(argv[3], "rank")) (void)g.map_shared_rank(window, -1);
      if (!strcmp(argv[3], "local")) (void)g.query_shared_rank(&g);
      if (!strcmp(argv[3], "wait")) g.barrier_wait();
      if (!strcmp(argv[3], "arrive")) {
        g.barrier_arrive();
        g.barrier_arrive();
      }
    });
    return 2;
  }
#endif
  std::vector<dim3> shapes;
  for (unsigned n = 1; n <= 12; ++n) shapes.emplace_back(n);
  shapes.emplace_back(3, 2, 1);
  shapes.emplace_back(1, 2, 2);
  shapes.emplace_back(2, 2, 2);
  for (dim3 shape : shapes) {
    const unsigned size = shape.x * shape.y * shape.z;
    dim3 grid(2 * shape.x, shape.y, shape.z);
    std::vector<unsigned> result(2 * size * threads * words);
    const size_t bytes = result.size() * sizeof(unsigned);
#ifdef __CUDACC__
    unsigned* dev;
    CHECK(cudaMalloc(&dev, bytes));
    CHECK(cudaMemset(dev, 0xdd, bytes));
    CHECK(cudaFuncSetAttribute(visit, cudaFuncAttributeNonPortableClusterSizeAllowed, size > 8));
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {shape.x, shape.y, shape.z};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = threads;
    cfg.dynamicSmemBytes = threads * sizeof(unsigned);
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    fprintf(stderr, "%ux%ux%u\n", shape.x, shape.y, shape.z);
    CHECK(cudaLaunchKernelEx(&cfg, visit, dev));
    CHECK(cudaMemcpy(result.data(), dev, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dev));
#else
    emu::run_grid(grid, threads, shape, threads * sizeof(unsigned),
                  [&] { visit(result.data()); }, size > emu::kPortableCluster);
#endif
    if (fwrite(result.data(), 1, bytes, stdout) != bytes) return 1;
  }
}
