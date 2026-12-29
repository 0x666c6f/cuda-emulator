// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
constexpr unsigned blocks = 4;
constexpr unsigned width = 8;
constexpr unsigned block_width = 32;
using Word = std::uint32_t;
using Recorded = std::uint64_t;
struct Record {
  Recorded inclusive, exclusive;
};
static_assert(sizeof(Record) == 16);

__host__ __device__ constexpr Word input(unsigned block, unsigned lane) {
  constexpr Word values[blocks][width] = {
    {0xfffffffdu, 2, 1, 0, 7, 0xffffffffu, 1, 9},
    {0x80000000u, 0x80000000u, 0xffffffffu, 1, 2, 0, 0xffffffffu, 17},
    {0, 1, 3, 5, 0x7fffffffu, 0x7fffffffu, 0xffffffffu, 0xfffffff0u},
    {1, 2, 4, 8, 16, 32, 64, 0xffffff81u},
  };
  return values[block][lane];
}

__global__ void sweep(Record* out, bool widened) {
  const auto group = cg::tiled_partition<width>(cg::this_thread_block());
  if (group.meta_group_rank() != 0) return;
  const unsigned block = blockIdx.x;
  const unsigned lane = group.thread_rank();
  auto& row = out[block * width + lane];
  const Word value = input(block, lane);
#ifdef __CUDACC__
  (void)widened;
#else
  // Fault control keeps a 64-bit accumulator through the output boundary.
  if (widened) {
    Recorded previous = 0;
    for (unsigned i = 0; i < lane; ++i) previous += input(block, i);
    row = {previous + value, previous};
    return;
  }
#endif
  const Word inclusive = cg::inclusive_scan(group, value, cg::plus<Word>{});
  const Word exclusive = cg::exclusive_scan(group, value, cg::plus<Word>{});
  row = {inclusive, exclusive};
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char**) {
  Record out[blocks * width]{};
#ifdef __CUDACC__
  if (argc != 1) return 2;
  Record* device_out;
  check(cudaMalloc(&device_out, sizeof out));
  sweep<<<blocks, block_width>>>(device_out, false);
  check(cudaGetLastError());
  check(cudaMemcpy(out, device_out, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device_out));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, block_width, 0, [&] { sweep(out, argc > 1); });
#endif
  return std::fwrite(out, 1, sizeof out, stdout) == sizeof out && !std::fflush(stdout) ? 0 : 1;
}
