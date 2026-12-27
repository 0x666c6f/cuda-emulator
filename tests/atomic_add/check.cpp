#include <algorithm>
#include <cstring>

#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"

namespace {
alignas(128) thread_local uint32_t words[2048];

bool tickets(uint64_t seed) {
  emu::B.rng = seed;
  constexpr uint32_t start = 0xffffffc0u;
  uint32_t counter[] = {17, start, 23};
  uint32_t global[128] = {}, local[2][64] = {};
  emu::run_grid(2, 64, 4, [&] {
    const auto t = threadIdx.x, b = blockIdx.x;
    if (!t) words[0] = 9u;
    __syncthreads();
    global[b * 64 + t] = atomicAdd(counter + 1, 1u) - start;
    local[b][t] = atomicAdd(words, 3u);
    __syncthreads();
    if (atomicAdd(words, 0u) != 201u) emu::stop("wrong shared sum");
  });
  // Each old value occurs once, independent of lane order, even across wraparound.
  std::sort(global, global + 128);
  for (uint32_t i = 0; i < 128; ++i)
    if (global[i] != i) return false;
  for (auto& block : local) {
    std::sort(block, block + 64);
    for (uint32_t i = 0; i < 64; ++i)
      if (block[i] != 9 + 3 * i) return false;
  }
  return counter[0] == 17 && counter[1] == 64 && counter[2] == 23;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  emu::shared_region(words, sizeof words);
  if (!strcmp(mode, "values")) {
    for (uint64_t seed : {1ull, 2ull, 3ull})
      if (!tickets(seed)) return 1;
    return 0;
  }
  uint32_t weight = 7;
  emu::weights(&weight, sizeof weight);
  if (!strcmp(mode, "atomic_host")) atomicAdd(words, 1u);
  emu::run_grid(1, 32, 4, [&] {
    if (threadIdx.x != 7) return;
    if (!strcmp(mode, "atomic_null")) atomicAdd(nullptr, 1u);
    if (!strcmp(mode, "atomic_unaligned")) atomicAdd((uint32_t*)((char*)words + 1), 1u);
    if (!strcmp(mode, "atomic_guard")) atomicAdd(words + 1, 0u);
    if (!strcmp(mode, "atomic_weights")) atomicAdd(&weight, 1u);
  });
  return 2;
}
