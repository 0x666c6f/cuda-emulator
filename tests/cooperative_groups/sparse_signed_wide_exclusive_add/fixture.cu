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
using Value = long long;
static_assert(sizeof(Word) == 8 && sizeof(Value) == 8);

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
    (1u << 2) | (1u << 11) | (1u << 20) | (1u << 29),
    (1u << 0) | (1u << 7) | (1u << 15) | (1u << 23) | (1u << 31),
    (1u << 5) | (1u << 25),
    (1u << 17),
  };
  constexpr Value operands[blocks][5] = {
    {0xfffffffell, 0x5ll,
     -0x100000008ll, -0x7ll},
    {-0x100000004ll, -0x4ll,
     0x10000000all, -0x2ll,
     0x300000001ll},
    {0x200000003ll, -0x100000006ll},
    {-0x200000005ll},
  };
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const unsigned lane_bit = 1u << lane;
  const unsigned mask = masks[block];
  if (!(mask & lane_bit)) return;

  const auto group = cg::coalesced_threads();
  const Value operand = operands[block][__popc(mask & (lane_bit - 1u))];
  auto& record = records[block * lanes + lane];
  record.rank = group.thread_rank();
  record.size = group.size();
  const Value result = use_inclusive
      ? cg::inclusive_scan(group, operand, cg::plus<Value>{})
      : cg::exclusive_scan(group, operand, cg::plus<Value>{});
  record.value = static_cast<Word>(result);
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
