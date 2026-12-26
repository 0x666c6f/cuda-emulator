/* Runs block_sum.cu, as it is, on the CPU. */
#include "api.h"
#include "cuda_builtins.h"

#include "block_sum.cu"

/* The shared memory of a launch, and 4,096 bytes behind it that a kernel must leave alone. */
constexpr size_t kShared = 2 * sizeof(uint32_t);
alignas(128) thread_local uint32_t warp_sum[(kShared + 4096) / sizeof(uint32_t)];

int main() {
  constexpr uint32_t kBlocks = 8, kThreads = 64;
  uint32_t in[kBlocks * kThreads], out[kBlocks] = {}, want[kBlocks] = {};
  for (uint32_t i = 0; i < kBlocks * kThreads; i++) want[i / kThreads] += in[i] = i * i;

  emu::require_build();
  emu::shared_region(warp_sum, sizeof warp_sum);
  emu::run_grid(kBlocks, kThreads, kShared, [&] { block_sum(in, out); });

  for (uint32_t b = 0; b < kBlocks; b++) {
    if (out[b] != want[b]) {
      fprintf(stderr, "block %u: %u, expected %u\n", b, out[b], want[b]);
      return 1;
    }
  }
  printf("%u blocks of %u threads: every sum is right\n", kBlocks, kThreads);
}
