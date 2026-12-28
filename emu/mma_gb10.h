/* mma_gb10.h: the MMAs of a GB10 beside emu::mma_fp16, with the sum of tensor_sum.h.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Opt in by including it; outside API 1. All 32 lanes of a warp call, each with its own fragments.
 *
 *   bf16   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
 *   e4m3   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
 *
 * D takes the place of C. For the form that starts from zero, pass zeros. */
#ifndef SPARKPLUG_EMU_MMA_GB10_H
#define SPARKPLUG_EMU_MMA_GB10_H

#include "cuda_emu.h"

namespace emu {
namespace mma_gb10 {

inline void bf16(float c[4], const uint32_t a[4], const uint32_t b[2]) { mma_k16<8, 7>(c, a, b); }

/* Lane l is thread t = l % 4 of quad g = l / 4. Byte j of
 *   A, register r   row g + 8 (r % 2), K index 16 (r / 2) + 4 t + j
 *   B, register r   column g, K index 16 r + 4 t + j
 * and register r of C is row g + 8 (r / 2), column 2 t + r % 2. A scale byte s stands for 2^(s − 127), 255 for a NaN. The
 * selectors {byte, thread} name it: for A the byte of threads 2 THREAD_A (row g) and 2 THREAD_A + 1 (row g + 8), for B that
 * of thread THREAD_B (column g). */
template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void e4m3_warp(Lane* const l[32]) {
  static_assert(BYTE_A < 4 && THREAD_A < 2 && BYTE_B < 4 && THREAD_B < 4, "selectors of scale_vec::1X");
  tensor::Factor a[16][32], b[8][32];
  uint32_t of_row[16], of_column[8];
  bool finite = true;
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t j = 0; j < 4; j++) {
      const auto take = [&](uint32_t word) {
        const tensor::Factor f = tensor::factor_e4m3(word >> (8 * j) & 255u);
        finite &= f.kind == tensor::Factor::finite;
        return f;
      };
      for (uint32_t r = 0; r < 4; r++) a[g + 8 * (r % 2)][16 * (r / 2) + 4 * t + j] = take(in[4 + r]);
      for (uint32_t r = 0; r < 2; r++) b[g][16 * r + 4 * t + j] = take(in[8 + r]);
    }
    if (t / 2 == THREAD_A) of_row[g + 8 * (t % 2)] = in[10] >> (8 * BYTE_A) & 255u;
    if (t == THREAD_B) of_column[g] = in[11] >> (8 * BYTE_B) & 255u;
  }
  for (uint32_t i = 0; i < 32; i++)
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), column = 2 * (i % 4) + r % 2;
      const float c = bits<float>(l[i]->in[r]);
      const int32_t scale = (int32_t)(of_row[row] + of_column[column]) - 254;
      const bool numbers = finite && (l[i]->in[r] & 0x7F800000u) != 0x7F800000u;
      const float d = of_row[row] == 255u || of_column[column] == 255u ? bits<float>(kNan)
                      : numbers                                         ? tensor::add<3, 32>(c, a[row], b[column], scale)
                                                                        : tensor::add_any<3, 32>(c, a[row], b[column], scale);
      l[i]->out[r] = bits<uint32_t>(d);
    }
}
template <uint32_t BYTE_A = 0, uint32_t THREAD_A = 0, uint32_t BYTE_B = 0, uint32_t THREAD_B = 0>
void e4m3(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t scale_a, uint32_t scale_b) {
  uint32_t in[12];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  in[10] = scale_a;
  in[11] = scale_b;
  memcpy(c, warp_op(e4m3_warp<BYTE_A, THREAD_A, BYTE_B, THREAD_B>, in, 12).out, 16);
}

}  // namespace mma_gb10
}  // namespace emu

#endif
