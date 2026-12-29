// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda/atomic>
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
#ifdef __CUDACC__
using Ref = cuda::atomic_ref<Word, cuda::thread_scope_device>;
constexpr std::size_t alignment = Ref::required_alignment;
#else
constexpr std::size_t alignment = alignof(Word);
#endif

constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
struct alignas(alignment) Record {
  Word before;
  alignas(alignment) Word value;
  Word after;
};
static_assert(sizeof(Record) == 12);
static_assert(offsetof(Record, value) % alignment == 0);

__global__ void update(Record* destinations, bool wrong_destination) {
  constexpr Word masks[] = {0x80000015u, 0x40000002u, 0x20000000u, 0x101u};
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const Word mask = masks[block];
  if (!(mask & (Word{1} << lane))) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  const Word bias = block == 1 ? 3 : 1;
  const Word value = block == 3 ? (lane == 0 ? 0xffffffffu : 1u) : lane + bias;
  const unsigned slot = wrong_destination && block == 0 ? 1 : block / 2;
#ifdef __CUDACC__
  const Ref destination(destinations[slot].value);
  cg::reduce_update_async(group, destination, value, cg::plus<Word>{});
#else
  // Model one relaxed addition of the whole group's reduction.
  const Word sum = cg::reduce(group, value, cg::plus<Word>{});
  if (group.thread_rank() == 0)
    __atomic_fetch_add(&destinations[slot].value, sum, __ATOMIC_RELAXED);
#endif
  group.sync();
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
  Record observed[] = {{0x53170000u, 11, 0xbcda0000u},
                       {0x53170001u, 0xfffffffcu, 0xbcda0001u}};
#ifdef __CUDACC__
  Record* destinations;
  check(cudaMalloc(&destinations, sizeof observed));
  check(cudaMemcpy(destinations, observed, sizeof observed, cudaMemcpyHostToDevice));
  update<<<blocks, lanes>>>(destinations, argc == 2);
  check(cudaGetLastError());
  check(cudaMemcpy(observed, destinations, sizeof observed, cudaMemcpyDeviceToHost));
  check(cudaFree(destinations));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { update(observed, argc == 2); });
#endif
  return std::fwrite(observed, 1, sizeof observed, stdout) == sizeof observed && !std::fflush(stdout) ? 0 : 1;
}
