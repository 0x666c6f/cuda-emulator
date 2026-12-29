// SPDX-License-Identifier: Apache-2.0
#ifdef __CUDACC__
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cuda/atomic>
#include <cuda_runtime.h>
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif
#include <cstddef>
#include <cstdio>
#include <cstdlib>

constexpr unsigned warp_size = 32;
constexpr unsigned width = 128;
constexpr unsigned tiles = 2;

struct Destinations {
  unsigned before, inclusive, exclusive, after;
};
struct Record {
  unsigned inclusive[width], exclusive[width];
  Destinations final;
};
static_assert(sizeof(unsigned) == 4 && sizeof(Record) == 1040);

HOST_DEVICE constexpr unsigned input(unsigned tile, unsigned lane) {
  return 1 + (5 * lane + 3 * (lane / warp_size) + 7 * tile) % (tile ? 17 : 11);
}
#undef HOST_DEVICE

#ifdef __CUDACC__
namespace cg = cooperative_groups;
using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
static_assert(alignof(Destinations) % Ref::required_alignment == 0);
static_assert(offsetof(Destinations, inclusive) % Ref::required_alignment == 0);
static_assert(offsetof(Destinations, exclusive) % Ref::required_alignment == 0);

__global__ void sweep(Destinations* words, Record* out) {
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<width>(block);
  const unsigned tile_index = tile.meta_group_rank();
  const unsigned lane = tile.thread_rank();
  auto& dst = words[tile_index];
  auto& row = out[tile_index];
  const Ref inclusive(dst.inclusive), exclusive(dst.exclusive);
  row.inclusive[lane] =
      cg::inclusive_scan_update(tile, inclusive, input(tile_index, lane), cg::plus<unsigned>{});
  block.sync();
  row.exclusive[lane] =
      cg::exclusive_scan_update(tile, exclusive, input(tile_index, lane), cg::plus<unsigned>{});
  block.sync();
  if (lane == 0)
    row.final = {dst.before, inclusive.load(cuda::memory_order_relaxed),
                 exclusive.load(cuda::memory_order_relaxed), dst.after};
}

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#else
// Contract model: scan each warp locally, then carry earlier warp totals.
void sweep(Destinations* words, Record* out, bool wrong_destination) {
  constexpr unsigned warps = width / warp_size;
  for (unsigned tile = 0; tile < tiles; ++tile) {
    auto& row = out[tile];
    unsigned sums[warps]{};
    for (unsigned lane = 0; lane < width; ++lane) {
      auto& local = sums[lane / warp_size];
      row.exclusive[lane] = local;
      local += input(tile, lane);
      row.inclusive[lane] = local;
    }
    const unsigned destination = wrong_destination && tile == 1 ? 0 : tile;
    const unsigned old_inclusive = words[tile].inclusive;
    const unsigned old_exclusive = words[destination].exclusive;
    unsigned carry = 0;
    for (unsigned warp = 0; warp < warps; ++warp) {
      for (unsigned i = 0; i < warp_size; ++i) {
        const unsigned lane = warp * warp_size + i;
        row.inclusive[lane] += old_inclusive + carry;
        row.exclusive[lane] += old_exclusive + carry;
      }
      carry += sums[warp];
    }
    words[tile].inclusive += carry;
    words[destination].exclusive += carry;
  }
  for (unsigned tile = 0; tile < tiles; ++tile) out[tile].final = words[tile];
}
#endif

int main(int argc, char**) {
  Destinations words[tiles] = {{0x1234b000u, 7, 13, 0xabcd0000u},
                               {0x1234b001u, 101, 211, 0xabcd0001u}};
  Record out[tiles]{};
#ifdef __CUDACC__
  if (argc != 1) return 2;
  Destinations* device_words;
  Record* device_out;
  check(cudaMalloc(&device_words, sizeof words));
  check(cudaMalloc(&device_out, sizeof out));
  check(cudaMemcpy(device_words, words, sizeof words, cudaMemcpyHostToDevice));
  sweep<<<1, tiles * width>>>(device_words, device_out);
  check(cudaGetLastError());
  check(cudaMemcpy(out, device_out, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device_out));
  check(cudaFree(device_words));
#else
  sweep(words, out, argc > 1);
#endif
  return std::fwrite(out, 1, sizeof out, stdout) == sizeof out && !std::fflush(stdout) ? 0 : 1;
}
