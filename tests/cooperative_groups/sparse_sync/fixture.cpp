// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <string_view>
#include <vector>

namespace cg = cooperative_groups;
constexpr unsigned mask_cases = 38;
constexpr unsigned block_size = 64;
constexpr unsigned fields = 8;

__device__ unsigned mask_for(unsigned scenario, unsigned warp) {
  switch (scenario) {
    case 0: return warp ? 0x40000112u : 0x80000021u;
    case 1: return warp ? 0x55555555u : 0xaaaaaaaau;
    case 2: return warp ? 0xc30000c3u : 0x0f0f0f0fu;
    case 3: return warp ? 0x80200001u : 0x40000005u;
    case 4: return warp ? 0x40000002u : 0x80000001u;
    case 5: return warp ? 0xfffffffeu : 0x7fffffffu;
    default: return 1u << ((scenario - 6 + warp * 13) % 32);
  }
}

__global__ void sweep(unsigned* out, bool stale) {
  __shared__ volatile unsigned mailboxes[2 * block_size];
  const unsigned scenario = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
  const unsigned mask = mask_for(scenario, warp);
  if (!(mask & (1u << lane))) return;
  auto group = cg::coalesced_threads();
  const unsigned size = group.size(), rank = group.thread_rank();
  const unsigned next = group.shfl(lane, (rank + 1) % size);
  const unsigned prev = group.shfl(lane, (rank + size - 1) % size);
  const unsigned base = warp * 32;
  unsigned* row = out + (scenario * block_size + t) * fields;

  row[0] = size;
  row[1] = rank;
  row[2] = next;
  row[3] = prev;
  mailboxes[t] = 0x51000000u | (scenario << 8) | t;
  group.sync();
  row[4] = mailboxes[base + next];
  row[5] = mailboxes[base + prev];

  mailboxes[block_size + t] = 0x52000000u | (scenario << 8) | t;
  cg::sync(group);
  row[6] = mailboxes[block_size + base + next];
  row[7] = mailboxes[block_size + base + prev];
#ifndef __CUDACC__
  if (stale && scenario == 0 && t == 0) row[6] = mailboxes[base + next];
#endif
}

int main(int argc, char** argv) {
  const bool stale = argc == 2 && std::string_view(argv[1]) == "stale";
  if (argc != 1 && !stale) return 2;
  std::vector<unsigned> rows(mask_cases * block_size * fields);
#ifdef __CUDACC__
  if (stale) return 2;
  unsigned* output;
  const auto bytes = rows.size() * sizeof(unsigned);
  if (cudaMalloc(&output, bytes) != cudaSuccess) return 1;
  if (cudaMemset(output, 0, bytes) != cudaSuccess) return 1;
  sweep<<<mask_cases, block_size>>>(output, false);
  if (cudaGetLastError() != cudaSuccess) return 1;
  if (cudaMemcpy(rows.data(), output, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  if (cudaFree(output) != cudaSuccess) return 1;
#else
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(dim3(mask_cases), dim3(block_size), 0, [&] { sweep(rows.data(), stale); });
#endif
  return std::fwrite(rows.data(), sizeof(unsigned), rows.size(), stdout) == rows.size() &&
         std::fflush(stdout) == 0 ? 0 : 1;
}
