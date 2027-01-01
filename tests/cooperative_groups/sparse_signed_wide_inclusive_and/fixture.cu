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
using Value = long long;
using Bits = std::uint64_t;
constexpr unsigned mask = 0x90402084u;
constexpr unsigned lanes = 32;

struct Record {
  std::uint32_t before;
  std::uint32_t after;
  std::uint32_t rank;
  std::uint32_t size;
  Bits prefix;
};
static_assert(sizeof(Record) == 24);
static_assert(sizeof(Value) == sizeof(Bits));

enum class Mode { nominal, physical_rank, wrong_operator };

__global__ void sweep(Record* records, Mode mode) {
  const unsigned lane = threadIdx.x;
  const unsigned lane_bit = 1u << lane;
  if (!(mask & lane_bit)) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  constexpr Bits operands[]{
      0xf0ff00ff8000000full, 0xc0f0ffffc000003full, 0x80f0f0ffc0000017ull,
      0x00f0f0ff40000013ull, 0x00f000ff00000011ull, 0x00f0000000000001ull,
  };
  const Value operand = static_cast<Value>(operands[__popc(mask & (lane_bit - 1u))]);
  const Value prefix = mode == Mode::wrong_operator
      ? cg::inclusive_scan(group, operand, cg::bit_or<Value>{})
      : cg::inclusive_scan(group, operand, cg::bit_and<Value>{});
  records[lane].rank = mode == Mode::physical_rank ? lane : group.thread_rank();
  records[lane].size = group.size();
  records[lane].prefix = static_cast<Bits>(prefix);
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
  Mode mode = Mode::nominal;
  if (argc == 2 && std::strcmp(argv[1], "physical-rank") == 0)
    mode = Mode::physical_rank;
  else if (argc == 2 && std::strcmp(argv[1], "wrong-operator") == 0)
    mode = Mode::wrong_operator;
  else if (argc != 1)
    return 2;

  Record records[lanes];
  for (unsigned lane = 0; lane < lanes; ++lane)
    records[lane] = {0x53170000u + lane, 0xbcda0000u + lane, 0xffffffffu, 0xffffffffu,
                     0xd4a0000020000000ull + lane};
#ifdef __CUDACC__
  Record* device = nullptr;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<1, lanes>>>(device, mode);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, lanes, 0, [&] { sweep(records, mode); });
#endif
  return std::fwrite(records, sizeof records, 1, stdout) == 1 && std::fflush(stdout) == 0 ? 0 : 1;
}
