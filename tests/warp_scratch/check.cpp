// SPDX-License-Identifier: Apache-2.0
#include "api.h"
#include "cuda_builtins.h"

namespace {
alignas(128) uint32_t words[64 + 1024];
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  auto mode = [&](const char* name) { return !strcmp(argv[1], name); };
  emu::require_build();
  emu::shared_region(words, sizeof words);
  if (mode("scratch_host")) emu::scratch_load(words);
  for (uint64_t seed = 1; seed <= 16; ++seed) {
    emu::B.rng = seed;
    unsigned wrong = 0, stale = 0, overwritten = 0;
    emu::run_grid(3, 64, 256, [&] {
      const unsigned t = threadIdx.x, peer = t ^ 1u;
      if (mode("scratch_unwritten")) emu::scratch_load(words + t);
      if (mode("scratch_bounds")) emu::scratch_store(words + 64, 1);
      if (mode("scratch_writers")) emu::scratch_store(words + t / 2, t);
      if (mode("scratch_owner")) emu::scratch_store(words + t % 32, t);
      if (mode("scratch_publish")) {
        emu::scratch_store(words + t, t);
        // Operand exchange can make all bytes look correct without ordering shared memory.
        (void)__shfl_xor_sync(0xffffffffu, t, 1);
        emu::scratch_load(words + peer);
      }
      if (mode("scratch_reuse")) {
        emu::scratch_store(words + t, t);
        __syncwarp();
        emu::scratch_load(words + peer);
        (void)__ballot_sync(0xffffffffu, true);
        emu::scratch_store(words + t, t + 64);
      }
      if (!mode("values")) return;

      // Raw access controls. Exactly one lane per pair is early, regardless of seed.
      words[t] = t;
      stale += words[peer] != peer;
      __syncwarp();
      overwritten += words[peer] != peer;
      words[t] = t + 64;
      __syncthreads();

      for (unsigned r = 0; r < 3; ++r) {
        const unsigned base = 100 * r + 1000 * blockIdx.x;
        emu::scratch_store(words + t, base + t);
        wrong += emu::scratch_load(words + t) != base + t;
        __syncwarp();
        wrong += emu::scratch_load(words + peer) != base + peer;
        if (r == 1) {
          __syncthreads();
        } else {
          __syncwarp();
        }
      }
    });
    if (wrong || stale != 96 || overwritten != 96) return 1;
  }
  return 0;
}
