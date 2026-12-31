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
using Word = unsigned long long;
static_assert(sizeof(Word) == 8);

constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
constexpr unsigned width = 4;
struct Record {
  std::uint32_t before;
  std::uint32_t after;
  Word value;
};
static_assert(sizeof(Record) == 16 && sizeof(Word) == 8);

__global__ void sweep(Record* records, bool equal_value) {
  const auto tile = cg::tiled_partition<width>(cg::this_thread_block());
  if (tile.meta_group_rank() != 0) return;

  constexpr Word operands[blocks][width] = {
    {0x80000000ffffffffull, 0x8000000080000000ull, 0x800000007fffffffull, 0x8000000000000000ull},
    {0x9000000100000005ull, 0x9000000100000006ull, 0x9000000100000004ull, 0x9000000100000000ull},
    {0x0000000180000001ull, 0x00000001ffffffffull, 0x0000000180000000ull, 0x0000000100000000ull},
    {0x0000000300000001ull, 0x0000000380000000ull, 0x00000003ffffffffull, 0x0000000300000000ull},
  };
  constexpr Word equal_penultimate[blocks] = {
    0x8000000080000000ull, 0x9000000100000005ull, 0x0000000180000001ull, 0x0000000300000001ull,
  };
  const unsigned block = blockIdx.x;
  const unsigned rank = tile.thread_rank();
  const Word operand = equal_value && rank == width - 2 ? equal_penultimate[block] : operands[block][rank];
  records[block * lanes + threadIdx.x].value = cg::exclusive_scan(tile, operand, cg::less<Word>{});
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
  if (argc > 2) return 2;
  Record records[blocks * lanes];
  for (unsigned i = 0; i < blocks * lanes; ++i)
    records[i] = {0x527a0000u + i, 0xb10c0000u + i, 0xd4a0000020000000ull + i};

#ifdef __CUDACC__
  Record* device;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<blocks, lanes>>>(device, argc == 2);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(records, argc == 2); });
#endif
  return std::fwrite(records, sizeof records, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
