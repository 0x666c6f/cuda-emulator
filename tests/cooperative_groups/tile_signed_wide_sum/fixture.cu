// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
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

__global__ void sweep(Record* records, bool low_word_only) {
  const auto tile = cg::tiled_partition<width>(cg::this_thread_block());
  if (tile.meta_group_rank() != 0) return;

  constexpr Word operands[blocks][width] = {
    {0x12345678fffffff0ull, 0xedcba98700000020ull, 0x0000000500000002ull, 0xfffffffb00000003ull},
    {0x20000002ffffffffull, 0xdffffffe00000001ull, 0x00000007ffffffffull, 0xfffffff900000100ull},
    {0x30000000fffffff0ull, 0xcffffffe00000001ull, 0x0000000100000005ull, 0xffffffff00000005ull},
    {0x10000000ffffffffull, 0xefffffff00000001ull, 0x0000000200000000ull, 0xfffffffe00000000ull},
  };
  const Word operand = operands[blockIdx.x][tile.thread_rank()];
  records[blockIdx.x * lanes + threadIdx.x].value = low_word_only
      ? Word(cg::reduce(tile, static_cast<std::uint32_t>(operand), cg::plus<std::uint32_t>{}))
      : bits<Word>(cg::reduce(tile, bits<Value>(operand), cg::plus<Value>{}));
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
