// SPDX-License-Identifier: Apache-2.0
// The .inc files are lines of Sparkplug's k03_linear.cuh and k03_batch.cu, unchanged. check.py writes them.
#include "mma_s8.h"
#include "api.h"
#include "cuda_builtins.h"

using emu::mma_m16n8k32_s8s8;
#include "constants.inc"

alignas(128) thread_local unsigned long long smem8[(16 * 72 * 4 * 2 + 4096) / 8];
struct Args {
  uint32_t rows, win, first, blocks, warps;
};
struct Unit {
  uint32_t word[32][4];  // c0, c1, zl, zh
};
struct Result {
  int d[32][4];
  float f[32][2];
};

template <int NS>
void kernel(const Args& bp, const uint16_t* x, const Unit* units, Result* results) {
  const struct { const uint16_t* x; uint32_t k; } p{x, (bp.first + bp.win) * 32u};
  const uint32_t R = bp.rows, nthreads = blockDim.x;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t = lane & 3u;
#include "shared.inc"
#include "stage.inc"
  const uint32_t w0 = bp.first;
  stage(w0, bp.win);
  __syncthreads();
  for (uint32_t g = w0; g < w0 + bp.win; g++) {
    const uint32_t at = (blockIdx.x * bp.warps + warp) * bp.win + g - w0;
    [[maybe_unused]] const uint32_t *in = units[at].word[lane], c0 = in[0], c1 = in[1], zl = in[2], zh = in[3];
#include "multiply.inc"
      Result& r = results[at * NS + q];
      memcpy(r.d[lane], d, 16);
      memcpy(r.f[lane], &f, 8);
    }
  }
}

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(smem8, sizeof smem8);
  if (argc != 2) return 2;
  const uint32_t ns = uint32_t(atoi(argv[1]));
  Args a;
  if (fread(&a, sizeof a, 1, stdin) != 1 || !ns || ns > 16 || a.rows > 2 * ns || a.win > 2) return 3;
  std::vector<uint16_t> x(a.rows * (a.first + a.win) * 32u);
  std::vector<Unit> units(a.blocks * a.warps * a.win);
  std::vector<Result> results(units.size() * ns);
  memset(results.data(), 0, results.size() * sizeof(Result));
  if (fread(x.data(), 2, x.size(), stdin) != x.size() || fread(units.data(), sizeof(Unit), units.size(), stdin) != units.size()) return 4;
  emu::run_grid(dim3(a.blocks), dim3(a.warps * 32), a.win * ns * 288u, [&] {
    switch (ns) {
#define CASE(N) case N: return kernel<N>(a, x.data(), units.data(), results.data());
      CASE(2) CASE(3) CASE(4) CASE(6) CASE(8) CASE(12) CASE(16)
    }
    emu::stop("a size the launcher does not have");
  });
  return fwrite(results.data(), sizeof(Result), results.size(), stdout) == results.size() ? 0 : 5;
}
