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

enum class Mode { exclusive_and, inclusive_and, exclusive_or };

__global__ void sweep(Record* records, Mode mode) {
  constexpr unsigned masks[blocks] = {
    (1u << 0) | (1u << 31),
    (1u << 2) | (1u << 6) | (1u << 11) | (1u << 17) | (1u << 25) | (1u << 30),
    (1u << 13),
    (1u << 4) | (1u << 12) | (1u << 23),
  };
  constexpr Word operands[blocks][6] = {
    {0xc000000080000003ull, 0x8000000180000001ull},
    {0xf0000000f000000full, 0xe0000000e0000007ull, 0xc0000000c0000003ull,
     0x8000000080000001ull, 0x8000000000000001ull, 0x0000000000000000ull},
    {0x8000200000000005ull},
    {0xc0000000f000000full, 0xc0000000f0000007ull, 0x40000000e0000003ull},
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
  switch (mode) {
    case Mode::exclusive_and:
      record.value = cg::exclusive_scan(group, operand, cg::bit_and<Word>{});
      break;
    case Mode::inclusive_and:
      record.value = cg::inclusive_scan(group, operand, cg::bit_and<Word>{});
      break;
    case Mode::exclusive_or:
      record.value = cg::exclusive_scan(group, operand, cg::bit_or<Word>{});
      break;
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
  Mode mode = Mode::exclusive_and;
  if (argc == 2 && std::strcmp(argv[1], "inclusive-control") == 0) {
    mode = Mode::inclusive_and;
  } else if (argc == 2 && std::strcmp(argv[1], "or-control") == 0) {
    mode = Mode::exclusive_or;
  } else if (argc != 1) {
    return 2;
  }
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
