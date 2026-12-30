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

constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
struct Record {
  std::uint32_t before;
  std::uint32_t after;
  std::uint32_t rank;
  std::uint32_t size;
  Word value;
};
static_assert(sizeof(Record) == 24);

__global__ void sweep(Record* records, bool signed_order) {
  constexpr unsigned masks[blocks] = {
    (1u << 3) | (1u << 16) | (1u << 29),
    (1u << 0) | (1u << 7) | (1u << 14) | (1u << 22) | (1u << 31),
    1u << 11,
    (1u << 2) | (1u << 12) | (1u << 18) | (1u << 24),
  };
  constexpr Word operands[blocks][5] = {
    {0x9000000000000005ull, 0x9000000000000003ull, 0x0000000000000001ull},
    {0x8000000000000101ull, 0x7000000000000202ull, 0x7000000000000103ull,
     0xf000000000000404ull, 0x0000000000000005ull},
    {0x8000000000000063ull},
    {0x2000000000000030ull, 0xa000000000000040ull, 0x2000000000000020ull, 0},
  };
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const unsigned lane_bit = 1u << lane;
  const unsigned mask = masks[block];
  if (!(mask & lane_bit)) return;

  const auto group = cg::coalesced_threads();
  const Word operand = operands[block][__popc(mask & (lane_bit - 1u))];
  auto& record = records[block * lanes + lane];
  record.rank = group.thread_rank();
  record.size = group.size();
  record.value = signed_order
      ? static_cast<Word>(cg::exclusive_scan(group, static_cast<long long>(operand), cg::less<long long>{}))
      : cg::exclusive_scan(group, operand, cg::less<Word>{});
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
  const bool signed_order = argc == 2 && std::strcmp(argv[1], "signed-control") == 0;
  if (argc != 1 && !signed_order) return 2;
  Record records[blocks * lanes];
  for (unsigned i = 0; i < blocks * lanes; ++i)
    records[i] = {0x527a0000u + i, 0xb10c0000u + i, 0xffffffffu, 0xffffffffu, 0xd4a0000020000000ull + i};

#ifdef __CUDACC__
  Record* device;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<blocks, lanes>>>(device, signed_order);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(records, signed_order); });
#endif
  return std::fwrite(records, sizeof records, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
