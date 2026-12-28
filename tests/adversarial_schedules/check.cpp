// SPDX-License-Identifier: Apache-2.0
#include "api.h"
#include "cuda_builtins.h"

namespace {
alignas(128) uint8_t shared[4096];
constexpr uint32_t blocks = 4, threads = 128;
uint32_t output[blocks][threads];
uint32_t published[blocks][4];
constexpr unsigned rounds = 4;
uint32_t trace[blocks][rounds * 4];
uint32_t cursor[blocks];

void fixture(bool mutant) {
  // Each thread owns an output word. The mutant reads a different warp's publication
  // before a block barrier; it is deliberately not a legal CUDA inter-warp communication.
  const uint32_t b = blockIdx.x, t = threadIdx.x, w = t / 32u;
  for (uint32_t r = 0; r < rounds; ++r) {
    if (t % 32 == 0) {
      trace[b][cursor[b]++] = 4 * r + w;
      published[b][w] = 1000 * r + 10 * b + w + 1;
    }
    __syncwarp();
  }
  if (!mutant) __syncthreads();
  output[b][t] = published[b][(w + 1) % 4] + t;
}
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  emu::B.rng = 123;
  const bool mutant = !strcmp(argv[1], "mutant");
  const bool save_trace = !strcmp(argv[1], "trace");
  if (!mutant && !save_trace && strcmp(argv[1], "control")) return 2;
  emu::run_grid(blocks, threads, 0, [=]{ fixture(mutant); });
  if (save_trace) {
    // Prove actual warp interleaving, not merely a different completion permutation.
    for (uint32_t b = 0; b < blocks; ++b) if (cursor[b] != rounds * 4) return 3;
  } else if (!mutant) {
    for (uint32_t b = 0; b < blocks; ++b)
      for (uint32_t t = 0; t < threads; ++t)
        if (output[b][t] != 1000 * (rounds - 1) + 10 * b + (t / 32 + 1) % 4 + 1 + t) return 3;
  }
  FILE* f = fopen(argv[2], "wb");
  if (!f) return 4;
  const size_t n = save_trace ? sizeof trace : sizeof output;
  const void* p = save_trace ? (const void*)trace : (const void*)output;
  return fwrite(p, 1, n, f) != n || fclose(f) != 0 ? 4 : 0;
}
