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

enum class ScanMode { inclusive, signed_order, exclusive };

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

__global__ void sweep(Record* records, ScanMode mode) {
  constexpr unsigned masks[blocks] = {
    (1u << 3) | (1u << 15) | (1u << 28),
    (1u << 6) | (1u << 30),
    (1u << 0) | (1u << 5) | (1u << 11) | (1u << 18) | (1u << 24) | (1u << 31),
    (1u << 9),
  };
  constexpr Word operands[blocks][6] = {
    {0x9000000000000011ull, 0x7000000000000022ull, 0x1000000000000033ull},
    {0x3000000000000044ull, 0x2000000000000055ull},
    {0x6000000000000066ull, 0xa000000000000077ull, 0x5000000000000088ull,
     0x8000000000000099ull, 0x70000000000000aaull, 0x00000001000000bbull},
    {0xd0000000000000ccull},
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
    case ScanMode::inclusive:
      record.value = cg::inclusive_scan(group, operand, cg::less<Word>{});
      break;
    case ScanMode::signed_order:
      record.value = static_cast<Word>(
          cg::inclusive_scan(group, static_cast<long long>(operand), cg::less<long long>{}));
      break;
    case ScanMode::exclusive:
      record.value = cg::exclusive_scan(group, operand, cg::less<Word>{});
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
  ScanMode mode = ScanMode::inclusive;
  if (argc == 2 && std::strcmp(argv[1], "signed-control") == 0)
    mode = ScanMode::signed_order;
  else if (argc == 2 && std::strcmp(argv[1], "exclusive-control") == 0)
    mode = ScanMode::exclusive;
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
