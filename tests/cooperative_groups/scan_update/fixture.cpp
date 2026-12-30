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
constexpr unsigned width = 8;
constexpr unsigned block_width = 32;

struct alignas(16) Destinations {
  unsigned before, inclusive, exclusive, after;
};
struct Record {
  unsigned inclusive[width], exclusive[width];
  Destinations final;
};
static_assert(sizeof(unsigned) == 4 && sizeof(Record) == 80);
#ifdef __CUDACC__
using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
static_assert(alignof(Destinations) % Ref::required_alignment == 0);
static_assert(offsetof(Destinations, inclusive) % Ref::required_alignment == 0);
static_assert(offsetof(Destinations, exclusive) % Ref::required_alignment == 0);
#endif

__global__ void sweep(Destinations* words, Record* observed, bool wrong_lane) {
  const auto group = cg::tiled_partition<width>(cg::this_thread_block());
  if (group.meta_group_rank() != 0) return;
  const unsigned block = blockIdx.x;
  const unsigned lane = group.thread_rank();
  const unsigned value = lane + 1;
  auto& dst = words[block];
  auto& row = observed[block];
#ifdef __CUDACC__
  (void)wrong_lane;
  const Ref inclusive(dst.inclusive), exclusive(dst.exclusive);
  row.inclusive[lane] = cg::inclusive_scan_update(group, inclusive, value, cg::plus<unsigned>{});
  row.exclusive[lane] = cg::exclusive_scan_update(group, exclusive, value, cg::plus<unsigned>{});
  group.sync();
  if (lane == 0)
    row.final = {dst.before, inclusive.load(cuda::memory_order_relaxed),
                 exclusive.load(cuda::memory_order_relaxed), dst.after};
#else
  // CPU reference uses the existing scan and one atomic addition per destination.
  const unsigned prefix = cg::inclusive_scan(group, value, cg::plus<unsigned>{});
  const unsigned preceding = cg::exclusive_scan(group, value, cg::plus<unsigned>{});
  const unsigned total = group.shfl(prefix, width - 1);
  unsigned old_inclusive = 0, old_exclusive = 0;
  if (lane == 0) {
    old_inclusive = __atomic_fetch_add(&dst.inclusive, total, __ATOMIC_RELAXED);
    old_exclusive = __atomic_fetch_add(&dst.exclusive, total, __ATOMIC_RELAXED);
  }
  row.inclusive[lane] = group.shfl(old_inclusive, 0) + prefix;
  unsigned exclusive = group.shfl(old_exclusive, 0) + preceding;
  if (wrong_lane && block == 0 && lane == 3) exclusive ^= 1;
  row.exclusive[lane] = exclusive;
  group.sync();
  if (lane == 0)
    row.final = {dst.before, __atomic_load_n(&dst.inclusive, __ATOMIC_RELAXED),
                 __atomic_load_n(&dst.exclusive, __ATOMIC_RELAXED), dst.after};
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
  Destinations words[blocks];
  Record observed[blocks]{};
  for (unsigned block = 0; block < blocks; ++block)
    words[block] = {0x1234b000u + block, 7, 7, 0xabcd0000u + block};
#ifdef __CUDACC__
  if (argc != 1) return 2;
  Destinations* device_words;
  Record* device_observed;
  check(cudaMalloc(&device_words, sizeof words));
  check(cudaMalloc(&device_observed, sizeof observed));
  check(cudaMemcpy(device_words, words, sizeof words, cudaMemcpyHostToDevice));
  sweep<<<blocks, block_width>>>(device_words, device_observed, false);
  check(cudaGetLastError());
  check(cudaMemcpy(observed, device_observed, sizeof observed, cudaMemcpyDeviceToHost));
  check(cudaFree(device_observed));
  check(cudaFree(device_words));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, block_width, 0, [&] { sweep(words, observed, argc > 1); });
#endif
  return std::fwrite(observed, 1, sizeof observed, stdout) == sizeof observed && !std::fflush(stdout) ? 0 : 1;
}
