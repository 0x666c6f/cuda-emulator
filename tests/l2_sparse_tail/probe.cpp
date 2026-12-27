// SPDX-License-Identifier: Apache-2.0
#define SPARKPLUG_EMU_SHFL_SYNC
#define SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR
#include "cuda_builtins.h"
#include <cuda_fp16.h>
#include "helpers.inc"

namespace {
constexpr unsigned mid = 256, width = 800, slots = 72, experts = 8;
constexpr unsigned codes = mid * width / 2, record = codes + mid / 32 * width;
constexpr unsigned shared_bytes = 4 * mid + 32 * 1024;
alignas(16) thread_local uint32_t smem[(shared_bytes + 4096) / 4];
}  // namespace
#include "sparse.inc"

// Compile a second copy with the vote narrowed to one warp. Keep the block fence.
static int warp_vote(bool routed) {
  const bool hit = __ballot_sync(0xffffffffu, routed) != 0;
  __syncthreads();
  return hit;
}
#undef __syncthreads_or
#define __syncthreads_or(predicate) warp_vote(predicate)
namespace mutant {
namespace {
alignas(16) thread_local uint32_t smem[(shared_bytes + 4096) / 4];
}
#include "sparse.inc"
}  // namespace mutant

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const bool warp = !strcmp(argv[1], "warp"), small = !strcmp(argv[1], "short-shared");
  const bool short_weights = !strcmp(argv[1], "short-weights");
  if (!warp && !small && !short_weights && strcmp(argv[1], "real")) return 2;
  alignas(16) static uint8_t rec[experts * record];
  static uint16_t h[slots * mid];
  static float output[slots * width + 32];
  memset(output, 0xa5, sizeof output);
  if (fread(rec, 1, sizeof rec, stdin) != sizeof rec || fread(h, 1, sizeof h, stdin) != sizeof h || getchar() != EOF || ferror(stdin)) return 2;
  const int32_t size = 1, expert = 7, count = 1, token = 11, slot = 5;
  const float weight = 0.25f;
  emu::B.rng = 133;
  emu::weights(rec, sizeof rec - unsigned(short_weights));
  emu::shared_region(warp ? mutant::smem : smem, sizeof smem - unsigned(small));
  auto launch = [&](auto kernel, auto params) {
    emu::run_grid(dim3(slots, 4), dim3(512), shared_bytes, [=] { kernel(params); });
  };
  auto params = [&](auto p) {
    p = {rec, record, codes, h, output + 16, &size, &expert, &count, &token, &slot, &weight, mid, width, 12, 6, experts, experts};
    return p;
  };
  if (warp)
    launch(mutant::k_w2_sparse, params(mutant::SparseP{}));
  else
    launch(k_w2_sparse, params(SparseP{}));
  return fwrite(output, 1, sizeof output, stdout) == sizeof output && !fflush(stdout) ? 0 : 3;
}
