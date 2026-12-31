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

struct MaxAsSigned {
  __device__ Word operator()(Word left, Word right) const {
    constexpr Word sign_bit = Word{1} << 63;
    return (left ^ sign_bit) < (right ^ sign_bit) ? right : left;
  }
};

__global__ void sweep(Record* records, bool signed_order) {
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<4>(block);
  constexpr Word operands[] = {
      0x7fffffffffffff11ull, 0x8000000000000022ull, 0x9000000000000033ull, 0xffffffffffff0044ull,
      0x8000000000000055ull, 0x7fffffffffffff66ull, 0x9000000000000077ull, 0xffffffffffff0088ull,
  };
  if (tile.meta_group_rank() >= 2) return;

  const unsigned lane = threadIdx.x;
  auto& record = records[lane];
  record.rank = tile.thread_rank();
  record.size = tile.size();
  record.value = signed_order
      ? cg::exclusive_scan(tile, operands[lane], MaxAsSigned{})
      : cg::exclusive_scan(tile, operands[lane], cg::greater<Word>{});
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
  const bool signed_order = argc == 2 && std::strcmp(argv[1], "signed-order-control") == 0;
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
