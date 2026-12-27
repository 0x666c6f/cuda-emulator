// SPDX-License-Identifier: Apache-2.0
#define SPARKPLUG_EMU_ATOMIC_MAX_U32
#include "cuda_builtins.h"

namespace {
alignas(128) thread_local uint32_t words[1027];

bool values() {
  // Include a drop across the sign bit, a tie and a decreasing suffix.
  const uint32_t inputs[] = {1675, 1674, 1675, 0x80000000u, 0x7fffffffu, ~0u, 0};
  const uint32_t states[] = {0, 1675, 1675, 1675, 0x80000000u, 0x80000000u, ~0u, ~0u};
  uint32_t global[] = {17, 0, 23};
  emu::run_grid(1, 32, 12, [&] {
    if (threadIdx.x != 7) return;
    words[0] = 31;
    words[1] = 0;
    words[2] = 37;
    for (unsigned i = 0; i < 7; ++i) {
      for (auto* ptr : {global + 1, words + 1}) {
        if (atomicMax(ptr, inputs[i]) != states[i] || *ptr != states[i + 1]) emu::stop("wrong old value or maximum");
      }
    }
  });
  return global[0] == 17 && global[2] == 23 && words[0] == 31 && words[2] == 37;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  emu::shared_region(words, sizeof words);
  if (!strcmp(mode, "values")) return values() ? 0 : 1;
  if (!strcmp(mode, "atomic_max_host")) atomicMax(words, 1u);
  uint32_t weight = 7;
  const bool overlap = !strcmp(mode, "atomic_max_overlap");
  if (overlap) emu::weights(reinterpret_cast<char*>(&weight) + 3, 1);
  else emu::weights(&weight, sizeof weight);
  emu::run_grid(1, 32, 4, [&] {
    if (threadIdx.x != 7) return;
    if (!strcmp(mode, "atomic_max_null")) atomicMax(nullptr, 1u);
    if (!strcmp(mode, "atomic_max_unaligned")) atomicMax(reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(words) + 1), 1u);
    if (!strcmp(mode, "atomic_max_guard")) atomicMax(words + 1, 1u);
    if (!strcmp(mode, "atomic_max_weights") || overlap) atomicMax(&weight, 0u);
  });
  return 2;
}
