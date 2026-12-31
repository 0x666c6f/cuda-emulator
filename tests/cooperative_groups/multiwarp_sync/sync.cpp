// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace cg = cooperative_groups;
constexpr unsigned parent_width = 256;
constexpr unsigned parent_blocks = 2;
constexpr unsigned phases = 2;
constexpr unsigned unwritten = 0xffffffffu;

template <unsigned Width>
__global__ void exercise(unsigned* out, bool stale) {
  __shared__ volatile unsigned writes[phases * parent_width];
  const auto parent = cg::this_thread_block();
#ifdef __CUDACC__
  const auto tile = cg::tiled_partition<Width>(parent);
  const unsigned parent_id = blockIdx.x;
  const unsigned tile_id = tile.meta_group_rank();
  const unsigned rank = tile.thread_rank();
  const unsigned index = parent.thread_rank();
#else
  // The host runs one logical tile per simulator block.
  constexpr unsigned tiles = parent_width / Width;
  const unsigned parent_id = blockIdx.x / tiles;
  const unsigned tile_id = blockIdx.x % tiles;
  const unsigned rank = parent.thread_rank();
  const unsigned index = rank;
#endif
  const unsigned logical_rank = tile_id * Width + rank;

  for (unsigned phase = 0; phase < phases; ++phase)
    writes[phase * parent_width + index] = unwritten;
  parent.sync();

  for (unsigned phase = 0; phase < phases; ++phase) {
    const unsigned bank = phase * parent_width;
    writes[bank + index] = 0x60000000u | (Width << 20) | (phase << 16) | (parent_id << 8) | logical_rank;
#ifdef __CUDACC__
    tile.sync();
#else
    if (stale) __syncwarp();
    else parent.sync();
#endif
    // Each lane reads its counterpart in every warp of the same tile.
    for (unsigned warp = 0; warp < Width / 32; ++warp) {
      const auto slot = ((parent_id * parent_width + logical_rank) * phases + phase) * (Width / 32) + warp;
      out[slot] = writes[bank + index - rank + warp * 32 + rank % 32];
    }
    // An extra rendezvous in only odd tiles tests independent tile progress
    // on CUDA. In the CPU model those tiles already have their own blocks.
    if (phase == 0 && (tile_id & 1)) {
#ifdef __CUDACC__
      tile.sync();
#else
      if (!stale) parent.sync();
#endif
    }
  }
}

#ifdef __CUDACC__
void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}
#endif

template <unsigned Width>
bool run(bool stale) {
  std::vector<unsigned> output(parent_width * parent_blocks * phases * (Width / 32));
#ifdef __CUDACC__
  unsigned* device;
  const auto bytes = output.size() * sizeof(unsigned);
  check(cudaMalloc(&device, bytes));
  check(cudaMemset(device, 0xff, bytes));
  exercise<Width><<<parent_blocks, parent_width>>>(device, false);
  check(cudaGetLastError());
  check(cudaMemcpy(output.data(), device, bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  emu::run_grid(dim3(parent_blocks * parent_width / Width), dim3(Width), 0,
                [&] { exercise<Width>(output.data(), stale); });
#endif
  return std::fwrite(output.data(), sizeof(unsigned), output.size(), stdout) == output.size();
}

int main(int argc, char** argv) {
  const bool stale = argc == 2 && std::string_view(argv[1]) == "stale";
  if (argc != 1 && !stale) return 2;
#ifdef __CUDACC__
  if (stale) return 2;
#else
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
#endif
  return run<64>(stale) && run<128>(stale) && std::fflush(stdout) == 0 ? 0 : 1;
}
