// SPDX-License-Identifier: Apache-2.0
// Built with nothing but a library to link: sparkplug::cuda_emulator, or sparkplug::cuda_emulator_races for the check.
#include "api.h"
#include "cuda_builtins.h"

namespace {
alignas(128) uint8_t region[2048 + 4096];
alignas(16) uint32_t from[64][4];
volatile uint32_t sink;
}  // namespace

int main(int argc, char** argv) {
  const bool row = argc == 2 && !strcmp(argv[1], "row"), issue = argc == 2 && !strcmp(argv[1], "issue");
  if (!row && !issue) return 2;
  uint32_t* const s = (uint32_t*)region;
  uint32_t wrong = 0;
  for (uint32_t i = 0; i < 256; i++) from[i / 4][i % 4] = 1000 + i;
  emu::require_build();
  emu::shared_region(region, sizeof region);
  for (uint64_t seed = 1; seed <= 16; seed++) {
    emu::B.rng = seed;
    emu::run_grid(2, 64, 2048, [&] {
      const uint32_t t = threadIdx.x, peer = t ^ 1;
      if (issue) {  // another lane may still read the row to which the copy is issued
        sink = s[4 * peer];
        __shfl_xor_sync(0xFFFFFFFFu, t, 1);
      }
      emu::copy_async(s + 4 * t, from[t], 16);
      emu::copies_commit();
      if (issue) __syncthreads();
      emu::copies_wait<0>();
      if (issue) return;
      // Each lane waited for its own copy, and only a shuffle is between it and the lane that gives the address of the row.
      __shfl_xor_sync(0xFFFFFFFFu, t, 1);
      uint32_t r[4];
      emu::ldmatrix_x4(r, s + 4 * peer);
      for (uint32_t m = 0; m < 4; m++) wrong += r[m] != from[((t % 32 / 4 + 8 * m) ^ 1) | (t & 32)][t % 4];
    });
  }
  printf("%u wrong\n", wrong);
  return wrong != 0;
}
