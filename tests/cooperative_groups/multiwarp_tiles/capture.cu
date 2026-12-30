// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cg = cooperative_groups;

struct TileRecord {
  unsigned size, rank, meta_rank, meta_size;
};
struct Record {
  TileRecord direct64, direct128, nested64;
};
static_assert(sizeof(Record) == 12 * sizeof(unsigned));

template <class Tile>
__device__ TileRecord metadata(const Tile& tile) {
  return {tile.size(), tile.thread_rank(), tile.meta_group_rank(), tile.meta_group_size()};
}

__global__ void capture(Record* out) {
  auto block = cg::this_thread_block();
  auto direct64 = cg::tiled_partition<64>(block);
  auto direct128 = cg::tiled_partition<128>(block);
  auto nested64 = cg::tiled_partition<64>(direct128);
  out[blockIdx.x * blockDim.x + block.thread_rank()] = {
      metadata(direct64), metadata(direct128), metadata(nested64)};
}

void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}

int main() {
  cudaDeviceProp device{};
  check(cudaGetDeviceProperties(&device, 0));
  std::fprintf(stderr, "%s sm_%d%d\n", device.name, device.major, device.minor);
  if (device.major != 12 || device.minor != 1) return 2;

  for (const unsigned block : {256u, 384u}) {
    std::vector<Record> rows(2 * block);
    const auto bytes = rows.size() * sizeof(Record);
    Record* output;
    check(cudaMalloc(&output, bytes));
    check(cudaMemset(output, 0xff, bytes));
    capture<<<2, block>>>(output);
    check(cudaGetLastError());
    check(cudaMemcpy(rows.data(), output, bytes, cudaMemcpyDeviceToHost));
    check(cudaFree(output));
    if (std::fwrite(rows.data(), sizeof(Record), rows.size(), stdout) != rows.size()) return 1;
  }
  return std::fflush(stdout) != 0;
}
