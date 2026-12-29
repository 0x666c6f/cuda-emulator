// SPDX-License-Identifier: Apache-2.0
#include "setup.h"
#include "k03_linear.cuh"
#include "batch.inc"

#ifndef __CUDACC__
namespace {
alignas(128) thread_local unsigned long long smem8[16384];
}
#endif

constexpr U groups = 48, columns = groups * 32, outputs = 96, tiles = outputs / 16;
constexpr U stride = groups * (256 + 32 + 8);
constexpr U weight_words = stride * tiles / 4;

template <int NS, int W>
static void batch(LinP p, U* y, U rows) {
  p.y = y;
  p.m = rows;
  BatchP bp{};
  bp.l = p;
  bp.parts = reinterpret_cast<float*>(y + p.m * outputs);
  constexpr U per_group = NS * 72 * 4;
  const dim3 grid = plan_units(bp, kBatchBlocks, tiles, groups, W, (kSmemLimit - W * 256) / per_group);
  const U warps = bp.rb * bp.tb;
  const U bytes = bp.win * per_group + warps * 256;
#ifdef __CUDACC__
  check(cudaFuncSetAttribute(k_linear_u4_batch<NS, W>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)kSmemLimit));
  k_linear_u4_batch<NS, W><<<grid, warps * 32, bytes>>>(bp);
  check(cudaGetLastError());
  k_linear_parts<<<(outputs + 63) / 64, 512>>>(bp);
  check(cudaGetLastError());
#else
  emu::shared_region(smem8, sizeof(smem8));
  emu::run_grid(grid, warps * 32, bytes, [&] { k_linear_u4_batch<NS, W>(bp); });
  emu::run_grid((outputs + 63) / 64, 512, 0, [&] { k_linear_parts(bp); });
#endif
}

int main() {
  Words in(weight_words + 32 * columns / 2);
  U seed = 0x82e0a37bu;
  for (U j = 0; j < in.size(); ++j) {
    const U t = (4 * j) % stride;
    const bool scale = t >= 256 * groups && t < 288 * groups;
    if (j >= weight_words) in[j] = 0x3c003c00u | (step(seed) & 0x83ff83ffu);
    else if (scale) in[j] = 0x39003900u | (step(seed) & 0x00ff00ffu);
    else in[j] = step(seed);
  }
  save("batch.in", in);
  const U ks = u4_ksplit(tiles, groups);
  // Full and incomplete pairs for every batch specialization above four rows.
  constexpr U shapes[] = {5, 6, 7, 8, 11, 12, 15, 16, 23, 24, 31, 32};
  U total_rows = 0;
  for (U m : shapes) total_rows += m;
  const U pitch = outputs * (ks + 1);
  const U size = total_rows * pitch;
  Buffers mem(in, size + 32, weight_words);
  LinP p{};
  p.w = reinterpret_cast<const uint8_t*>(mem.x);
  p.stride = stride;
  p.x = reinterpret_cast<const BF*>(mem.x + weight_words);
  p.epilogue = SPK_EPI_F32;
  p.n = outputs;
  p.k = columns;
  p.ksplit = ks;
  U* y = mem.y;
  for (U rows : shapes) {
    if (rows <= 6) batch<3, 24>(p, y, rows);
    else if (rows <= 8) batch<4, 24>(p, y, rows);
    else if (rows <= 12) batch<6, 16>(p, y, rows);
    else if (rows <= 16) batch<8, 16>(p, y, rows);
    else if (rows <= 24) batch<12, 16>(p, y, rows);
    else batch<16, 8>(p, y, rows);
    y += rows * pitch;
  }
  Words out = mem.result();
  save("batch.out", out);
  finite_output(out, 0, size);
  for (U j = size; j < out.size(); ++j)
    if (out[j] != guard) return 9;
  const U* ref = out.data() + (total_rows - 32) * pitch;
  U offset = 0;
  for (U rows : shapes) {
    for (U part = 0; part <= ks; ++part) {
      // The final rows and every intermediate column split have identical
      // inputs across launches, even when the last pair is incomplete.
      if (memcmp(out.data() + offset + part * rows * outputs, ref + part * 32 * outputs,
                 rows * outputs * sizeof(U))) return 10;
    }
    offset += rows * pitch;
  }
  printf("all twelve shapes agree on common output rows and partial sums\n");
}
