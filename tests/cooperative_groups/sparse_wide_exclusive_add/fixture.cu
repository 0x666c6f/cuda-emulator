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

__global__ void sweep(Record* records, bool use_inclusive) {
  constexpr unsigned masks[blocks] = {
    (1u << 1) | (1u << 10) | (1u << 19) | (1u << 30),
    (1u << 0) | (1u << 6) | (1u << 13) | (1u << 22) | (1u << 31),
    (1u << 4) | (1u << 16) | (1u << 27),
    1u << 12,
  };
  constexpr Word operands[blocks][5] = {
    {0x00000000fffffffeull, 0x5ull, 0x0000000200000007ull, 0x000000040000000bull},
    {0xfffffffffffffff0ull, 0x31ull, 0x0000000200000005ull, 0xfffffff0ull, 0x17ull},
    {0x8000000000000000ull, 0x8000000000000000ull, 0x0000000100000001ull},
    {0xd000000000000007ull},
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
  record.value = use_inclusive ? cg::inclusive_scan(group, operand, cg::plus<Word>{})
                               : cg::exclusive_scan(group, operand, cg::plus<Word>{});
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
  const bool use_inclusive = argc == 2 && std::strcmp(argv[1], "inclusive-control") == 0;
  if (argc != 1 && !use_inclusive) return 2;
  Record records[blocks * lanes];
  for (unsigned i = 0; i < blocks * lanes; ++i)
    records[i] = {0x527a0000u + i, 0xb10c0000u + i, 0xffffffffu, 0xffffffffu, 0xd4a0000020000000ull + i};

#ifdef __CUDACC__
  Record* device;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<blocks, lanes>>>(device, use_inclusive);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(records, use_inclusive); });
#endif
  return std::fwrite(records, sizeof records, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
