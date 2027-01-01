// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
using Word = unsigned long long;
static_assert(sizeof(Word) == 8);

constexpr unsigned blocks = 1;
constexpr unsigned lanes = 32;
struct Record {
  std::uint32_t before;
  std::uint32_t after;
  std::uint32_t rank;
  std::uint32_t size;
  Word value;
};
static_assert(sizeof(Record) == 24);

enum class ScanMode { isolated, zero_tile_start, joined };

__global__ void sweep(Record* records, ScanMode mode) {
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<4>(block);
  const auto joined = cg::tiled_partition<8>(block);
  constexpr Word operands[] = {
      0x17ffffff0ull, 0x210000000ull, 0x310000000ull, 0x470000020ull,
      0x540000001ull, 0x630000002ull, 0x720000003ull, 0x870000004ull,
  };
  if (tile.meta_group_rank() >= 2) return;

  const unsigned lane = threadIdx.x;
  auto& record = records[lane];
  record.rank = tile.thread_rank();
  record.size = tile.size();
  const Word operand = operands[lane];
  if (mode == ScanMode::joined) {
    record.value = cg::inclusive_scan(joined, operand, cg::plus<Word>{});
  } else {
    const Word inclusive = cg::inclusive_scan(tile, operand, cg::plus<Word>{});
    record.value = mode == ScanMode::zero_tile_start && record.rank == 0 ? 0 : inclusive;
  }
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char** argv) {
  ScanMode mode = ScanMode::isolated;
  if (argc == 2 && std::strcmp(argv[1], "zero-tile-start-control") == 0)
    mode = ScanMode::zero_tile_start;
  else if (argc == 2 && std::strcmp(argv[1], "cross-tile-control") == 0)
    mode = ScanMode::joined;
  else if (argc != 1)
    return 2;
  Record records[blocks * lanes];
  for (unsigned i = 0; i < blocks * lanes; ++i)
    records[i] = {0x527a0000u + i, 0xb10c0000u + i, 0xffffffffu, 0xffffffffu, 0xd4a0000020000000ull + i};

#ifdef __CUDACC__
  Record* device;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<blocks, lanes>>>(device, mode);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(records, mode); });
#endif
  return std::fwrite(records, sizeof records, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
