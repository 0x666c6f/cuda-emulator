/* mma_ada.h: the FP16, BF16 and E4M3 MMAs of an Ada Lovelace GPU (sm_89, RTX 4060 Ti), using tensor_sum.h.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Opt in by including it; outside API 1. All 32 lanes of a warp call, each with its own fragments.
 *
 *   fp16   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32   (2 x K=8, kFrac=24, RTZ/RTZ, unnormalized product exp)
 *   bf16   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (2 x K=8, kFrac=24, RTZ/RTZ, unnormalized product exp)
 *   tf32   mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32  (2 x K=4, kFrac=24, RTZ/RTZ, truncates input bits 0..12)
 *   e4m3   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (2 x K=16, kFrac=13, 14-bit RTZ output)
 *
 * D takes the place of C. For the form that starts from zero, pass zeros. */
#ifndef CUDA_EMU_MMA_ADA_H
#define CUDA_EMU_MMA_ADA_H

#include "cuda_emu.h"

namespace emu {
namespace mma_ada {

template <int E, int M>
inline void k16_warp(Lane* const l[32]) {
  tensor::Factor a[16][16], b[8][16];
  for (uint32_t t = 0; t < 32; t++) {
    const uint32_t *in = l[t]->in, q = 2 * (t % 4);
    for (uint32_t e = 0; e < 8; e++)
      a[t / 4 + 8 * (e / 2 % 2)][q + e % 2 + 8 * (e / 4)] = tensor::factor<E, M>(in[4 + e / 2] >> (16 * (e % 2)) & 0xFFFFu);
    for (uint32_t e = 0; e < 4; e++)
      b[t / 4][8 * (e / 2) + q + e % 2] = tensor::factor<E, M>(in[8 + e / 2] >> (16 * (e % 2)) & 0xFFFFu);
  }
  for (uint32_t t = 0; t < 32; t++) {
    for (uint32_t e = 0; e < 4; e++) {
      const tensor::Factor *x = a[t / 4 + 8 * (e / 2)], *y = b[2 * (t % 4) + e % 2];
      float acc = bits<float>(l[t]->in[e]);
      for (int p = 0; p < 2; p++) {
        bool finite = (bits<uint32_t>(acc) & 0x7F800000u) != 0x7F800000u;
        for (int k = 0; k < 8; k++)
          finite &= x[8 * p + k].kind == tensor::Factor::finite && y[8 * p + k].kind == tensor::Factor::finite;
        acc = finite ? tensor::add<M, 8, 24, 24>(acc, x + 8 * p, y + 8 * p, 0)
                     : tensor::add_any<M, 8, 24, 24>(acc, x + 8 * p, y + 8 * p, 0);
      }
      l[t]->out[e] = bits<uint32_t>(acc);
    }
  }
}

template <int E, int M>
inline void k16(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(k16_warp<E, M>, in, 10).out, 16);
}

inline void fp16(float c[4], const uint32_t a[4], const uint32_t b[2]) { k16<5, 10>(c, a, b); }
inline void bf16(float c[4], const uint32_t a[4], const uint32_t b[2]) { k16<8, 7>(c, a, b); }

inline void e4m3_warp(Lane* const l[32]) {
  tensor::Factor a[16][32], b[8][32];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t j = 0; j < 4; j++) {
      for (uint32_t r = 0; r < 4; r++)
        a[g + 8 * (r % 2)][16 * (r / 2) + 4 * t + j] = tensor::factor_e4m3(in[4 + r] >> (8 * j) & 255u);
      for (uint32_t r = 0; r < 2; r++)
        b[g][16 * r + 4 * t + j] = tensor::factor_e4m3(in[8 + r] >> (8 * j) & 255u);
    }
  }
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      float acc = bits<float>(l[i]->in[r]);
      for (int p = 0; p < 2; p++) {
        bool finite = (bits<uint32_t>(acc) & 0x7F800000u) != 0x7F800000u;
        for (int k = 0; k < 16; k++)
          finite &= a[row][16 * p + k].kind == tensor::Factor::finite && b[col][16 * p + k].kind == tensor::Factor::finite;
        acc = finite ? tensor::add<3, 16, 13, 14>(acc, a[row] + 16 * p, b[col] + 16 * p, 0)
                     : tensor::add_any<3, 16, 13, 14>(acc, a[row] + 16 * p, b[col] + 16 * p, 0);
      }
      l[i]->out[r] = bits<uint32_t>(acc);
    }
  }
}

inline void e4m3(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(e4m3_warp, in, 10).out, 16);
}

/* TF32 drops the low 13 mantissa bits of binary32 (RTZ mask 0xFFFFE000u). */
inline tensor::Factor factor_tf32(uint32_t word) { return tensor::factor<8, 10>((word >> 13) & 0x7FFFFu); }

inline void tf32_warp(Lane* const l[32]) {
  tensor::Factor a[16][8], b[8][8];
  for (uint32_t lane = 0; lane < 32; lane++) {
    const uint32_t *in = l[lane]->in, g = lane / 4, t = lane % 4;
    for (uint32_t h = 0; h < 2; h++) {
      a[g][4 * h + t] = factor_tf32(in[4 + 2 * h]);
      a[g + 8][4 * h + t] = factor_tf32(in[4 + 2 * h + 1]);
      b[g][4 * h + t] = factor_tf32(in[8 + h]);
    }
  }
  for (uint32_t lane = 0; lane < 32; lane++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = lane / 4 + 8 * (r / 2), col = 2 * (lane % 4) + r % 2;
      float acc = bits<float>(l[lane]->in[r]);
      for (int p = 0; p < 2; p++) {
        bool finite = (bits<uint32_t>(acc) & 0x7F800000u) != 0x7F800000u;
        for (int k = 0; k < 4; k++)
          finite &= a[row][4 * p + k].kind == tensor::Factor::finite && b[col][4 * p + k].kind == tensor::Factor::finite;
        acc = finite ? tensor::add<10, 4, 24, 24>(acc, a[row] + 4 * p, b[col] + 4 * p, 0)
                     : tensor::add_any<10, 4, 24, 24>(acc, a[row] + 4 * p, b[col] + 4 * p, 0);
      }
      l[lane]->out[r] = bits<uint32_t>(acc);
    }
  }
}

inline void tf32(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(tf32_warp, in, 10).out, 16);
}

}  // namespace mma_ada
}  // namespace emu

#endif
