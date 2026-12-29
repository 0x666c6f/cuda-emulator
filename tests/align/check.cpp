// SPDX-License-Identifier: Apache-2.0
// __align__ in the three places where kernels have it: shared memory with a size of its own, shared memory whose size the launch gives, and a type.
#include "cuda_builtins.h"
#define __align__(n) __attribute__((aligned(n)))  // a caller may still bring the same text, without a warning
#include <stdio.h>
#include <stdlib.h>

struct __align__(16) Row {
  uint32_t word[2];
};
static_assert(alignof(Row) == 16 && sizeof(Row) == 16, "the alignment of a type");
static_assert(alignof(uint4) == 16, "the types of the header are as before");

constexpr uint32_t kThreads = 64, kBytes = 4 * kThreads;
alignas(128) thread_local unsigned char smem[kBytes + 4096];  // what the launch gives

static uint32_t sum[2][kThreads], places[4];
__global__ void kernel() {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ char before;  // so that the next one is not aligned by chance
  __shared__ __align__(64) uint32_t table[3][kThreads];
  const uint32_t t = threadIdx.x;
  before = 1;
  uint32_t* const dynamic = reinterpret_cast<uint32_t*>(smem);
  dynamic[t] = t + 1;
  table[blockIdx.x][t] = 1000 * (blockIdx.x + 1) + t;
  __syncthreads();
  sum[blockIdx.x][t] = dynamic[(t + 1) % kThreads] + table[blockIdx.x][(t + 33) % kThreads] + uint32_t(before) - 1;
  if (t == 0) places[0] = uint32_t(uintptr_t(table) % 64), places[1] = uint32_t(uintptr_t(smem) % 16);
}

int main() {
  emu::shared_region(smem, sizeof smem);
  emu::run_grid(2, kThreads, kBytes, kernel);
  uint32_t wrong = places[0] + places[1];
  for (uint32_t b = 0; b < 2; ++b)
    for (uint32_t t = 0; t < kThreads; ++t) wrong += sum[b][t] != (t + 1) % kThreads + 1 + 1000 * (b + 1) + (t + 33) % kThreads;
  printf("%u words, %u wrong\n", 2 * kThreads, wrong);
  return wrong != 0;
}
