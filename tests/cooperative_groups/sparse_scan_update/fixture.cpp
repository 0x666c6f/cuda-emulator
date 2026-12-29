// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#ifdef __CUDACC__
#include <cuda/atomic>
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
constexpr unsigned seed = 7;
constexpr unsigned guard = 0xdeadbeefu;

struct Record {
  unsigned size, rank, leader, inclusive, exclusive, inclusive_atomic, exclusive_atomic;
};
static_assert(sizeof(unsigned) == 4 && sizeof(Record) == 7 * sizeof(unsigned));
#ifdef __CUDACC__
using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
static_assert(alignof(Record) % Ref::required_alignment == 0);
static_assert(offsetof(Record, inclusive_atomic) % Ref::required_alignment == 0);
static_assert(offsetof(Record, exclusive_atomic) % Ref::required_alignment == 0);
#endif

__host__ __device__ unsigned mask_for(unsigned block) {
  constexpr unsigned masks[blocks] = {0x80080824u, 0xaaaaaaaau, 1u << 29, 0x41010010u};
  return masks[block];
}

__global__ void sweep(Record* records, bool wrong_rank) {
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const unsigned mask = mask_for(block);
  if (!(mask & (1u << lane))) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  const unsigned rank = group.thread_rank();
  const unsigned leader = group.shfl(lane, 0);
  auto* rows = records + block * lanes;
  auto& dst = rows[leader];
  auto& row = rows[lane];
  row.size = group.size();
  row.leader = leader;
#ifdef __CUDACC__
  (void)wrong_rank;
  row.rank = rank;
  const unsigned value = rank + 1;
  const Ref inclusive(dst.inclusive_atomic), exclusive(dst.exclusive_atomic);
  row.inclusive = cg::inclusive_scan_update(group, inclusive, value, cg::plus<unsigned>{});
  row.exclusive = cg::exclusive_scan_update(group, exclusive, value, cg::plus<unsigned>{});
#else
  // Only the input and reported rank are corrupted. Collectives retain the
  // real membership and rank, so the control remains a valid execution.
  row.rank = wrong_rank ? lane : rank;
  const unsigned value = row.rank + 1;
  const unsigned prefix = cg::inclusive_scan(group, value, cg::plus<unsigned>{});
  const unsigned preceding = cg::exclusive_scan(group, value, cg::plus<unsigned>{});
  const unsigned total = group.shfl(prefix, group.size() - 1);
  unsigned old_inclusive = 0, old_exclusive = 0;
  if (rank == 0) {
    old_inclusive = __atomic_fetch_add(&dst.inclusive_atomic, total, __ATOMIC_RELAXED);
    old_exclusive = __atomic_fetch_add(&dst.exclusive_atomic, total, __ATOMIC_RELAXED);
  }
  row.inclusive = group.shfl(old_inclusive, 0) + prefix;
  row.exclusive = group.shfl(old_exclusive, 0) + preceding;
#endif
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
  Record records[blocks * lanes];
  for (auto& row : records) row = {guard, guard, guard, guard, guard, seed, seed};
#ifdef __CUDACC__
  if (argc != 1) return 2;
  Record* device_records;
  check(cudaMalloc(&device_records, sizeof records));
  check(cudaMemcpy(device_records, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<blocks, lanes>>>(device_records, false);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device_records, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device_records));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(records, argc > 1); });
#endif
  return std::fwrite(records, 1, sizeof records, stdout) == sizeof records && !std::fflush(stdout) ? 0 : 1;
}
