// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda/atomic>
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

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
  Word alternate;
  Word after;
};
static_assert(sizeof(Record) == 16);
static_assert(offsetof(Record, value) % alignment == 0);

__global__ void update(Record* destinations, bool or_instead) {
  constexpr Word masks[] = {0x81008021u, 0x40001002u, 0x20000000u, 0x101u};
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const Word mask = masks[block];
  if (!(mask & (Word{1} << lane))) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  constexpr Word inputs[][5] = {
    {0xffffffffu, 0x80000003u, 0xc000000fu, 0xa0000007u, 0x90000003u},
    {0x80000001u, 0x80000003u, 0x00000005u},
    {0x90000005u},
    {0xc000001cu, 0x8000000au},
  };
  const Word value = inputs[block][group.thread_rank()];
  auto& target = destinations[block].value;
#ifdef __CUDACC__
  const Ref destination(target);
  if (or_instead)
    cg::reduce_update_async(group, destination, value, cg::bit_or<Word>{});
  else
    cg::reduce_update_async(group, destination, value, cg::bit_and<Word>{});
#else
  // Model one relaxed atomic update with the whole group's reduction.
  const Word reduced = or_instead
      ? cg::reduce(group, value, cg::bit_or<Word>{})
      : cg::reduce(group, value, cg::bit_and<Word>{});
  if (group.thread_rank() == 0) {
    if (or_instead)
      __atomic_fetch_or(&target, reduced, __ATOMIC_RELAXED);
    else
      __atomic_fetch_and(&target, reduced, __ATOMIC_RELAXED);
  }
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
  Record observed[] = {{0x53170000u, 0xb0000017u, 0x64280000u, 0xbcda0000u},
                       {0x53170001u, 0x80000010u, 0x64280001u, 0xbcda0001u},
                       {0x53170002u, 0x90000005u, 0x64280002u, 0xbcda0002u},
                       {0x53170003u, 0xc0000018u, 0x64280003u, 0xbcda0003u}};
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
