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
struct Record {
  std::uint32_t before;
  std::uint32_t after;
  std::uint32_t rank;
  std::uint32_t size;
  Word value;
};
static_assert(sizeof(Record) == 24);

__global__ void sweep(Record* records, bool use_or) {
  constexpr unsigned masks[blocks] = {
    (1u << 2) | (1u << 11) | (1u << 30),
    (1u << 1) | (1u << 6) | (1u << 14) | (1u << 25) | (1u << 31),
    (1u << 4) | (1u << 10) | (1u << 19) | (1u << 27),
    1u << 28,
  };
  constexpr Word operands[blocks][5] = {
    {0x8000000000000001ull, 0x8000000000000002ull, 0x0100000080000000ull},
    {0x8000000000000001ull, 0x4000000000000001ull, 0x2000000000000002ull,
     0x1000000000000004ull, 0x0100000080000000ull},
    {0x8000000000000001ull, 0x8000000000000001ull, 0x4000000000000002ull, 0x0100000080000000ull},
    {0x0100000080000000ull},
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
  record.value = use_or ? cg::exclusive_scan(group, operand, cg::bit_or<Word>{})
                        : cg::exclusive_scan(group, operand, cg::bit_xor<Word>{});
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
    records[i] = {0x527a0000u + i, 0xb10c0000u + i, 0xffffffffu, 0xffffffffu, 0xd4a0000020000000ull + i};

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
