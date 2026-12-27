// SPDX-License-Identifier: Apache-2.0
// Thread 0 stores a word and thread 1 loads it. The shuffle between them orders nothing, the __syncwarp does.
#pragma once
#include "api.h"
#include "cuda_builtins.h"

namespace {
int pair(bool race) {
  alignas(128) static uint32_t s[64 + 1024];  // with the guard
  uint32_t got = 0;
  emu::require_build();
  emu::shared_region(s, sizeof s);
  emu::B.rng = 1;
  emu::run_grid(1, 32, 256, [&] {
    if (threadIdx.x == 0) s[5] = 1005;
    if (race)
      __shfl_xor_sync(0xFFFFFFFFu, threadIdx.x, 1);
    else
      __syncwarp();
    if (threadIdx.x == 1) got = s[5];
  });
  printf("%s %u\n", race ? "race" : "clean", got);
  return got != 1005;
}
}  // namespace
