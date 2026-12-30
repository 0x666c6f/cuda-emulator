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
static_assert(sizeof(Value) == sizeof(Word));

template <class To, class From>
__device__ To bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To result;
  memcpy(&result, &value, sizeof result);
  return result;
}
constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
constexpr unsigned width = 4;
struct Record {
  std::uint32_t before;
  std::uint32_t after;
  Word value;
};
static_assert(sizeof(Record) == 16 && sizeof(Word) == 8);

__global__ void sweep(Record* records, bool unsigned_order) {
  const auto tile = cg::tiled_partition<width>(cg::this_thread_block());
  if (tile.meta_group_rank() != 0) return;

  constexpr Word operands[blocks][width] = {
    {0xfffffffffffffffeull, 0x0000000000000000ull, 0x0000000180000000ull, 0x80000000ffffffffull},
    {0x8000000080000000ull, 0x80000000ffffffffull, 0x7ffffffeffffffffull, 0x7fffffffffffffffull},
    {0xfffffffe00000000ull, 0xfffffffe80000000ull, 0xfffffffeffffffffull, 0x00000002ffffffffull},
    {0x8000000000000001ull, 0x80000000ffffffffull, 0x8000000080000000ull, 0x8000000100000000ull},
  };
  const unsigned block = blockIdx.x;
  const Word operand = operands[block][tile.thread_rank()];
  records[block * lanes + threadIdx.x].value = unsigned_order
      ? cg::inclusive_scan(tile, operand, cg::greater<Word>{})
      : bits<Word>(cg::inclusive_scan(tile, bits<Value>(operand), cg::greater<Value>{}));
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
