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

enum class ScanMode { isolated, drop_second_carry, include_last_operand };

__global__ void sweep(Record* records, ScanMode mode) {
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<4>(block);
  constexpr Word operands[] = {
      0x1fffffffdull, 0x200000008ull, 0x3ffffffffull, 0x400000003ull,
      0x4fffffffdull, 0x200000009ull, 0x100000002ull, 0x100000010ull,
  };
  if (tile.meta_group_rank() >= 2) return;

  const unsigned lane = threadIdx.x;
  auto& record = records[lane];
  record.rank = tile.thread_rank();
  record.size = tile.size();
  record.value = cg::exclusive_scan(tile, operands[lane], cg::plus<Word>{});
  if (tile.meta_group_rank() == 0 && record.rank == tile.size() - 1) {
    if (mode == ScanMode::drop_second_carry)
      record.value -= Word{1} << 32;
    else if (mode == ScanMode::include_last_operand)
      record.value += operands[lane];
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
  if (argc == 2 && std::strcmp(argv[1], "drop-second-carry-control") == 0)
    mode = ScanMode::drop_second_carry;
  else if (argc == 2 && std::strcmp(argv[1], "include-last-operand-control") == 0)
    mode = ScanMode::include_last_operand;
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
