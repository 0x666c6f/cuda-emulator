// SPDX-License-Identifier: Apache-2.0
// Opt in by including this header. Only mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
#ifndef SPARKPLUG_EMU_MMA_S8_H
#define SPARKPLUG_EMU_MMA_S8_H

#include "cuda_emu.h"

namespace emu {
namespace s8_detail {

inline int byte(uint32_t word, unsigned i) {
  const int bits = (word >> (8 * i)) & 255u;
  return bits < 128 ? bits : bits - 256;
}

// PTX 9.5 section 9.7.16.5.10. Registers alternate A row halves before
// advancing by 16 in K. Each group of four lanes supplies one B column.
inline void warp(Lane* const lanes[32]) {
  int a[16][32], b[8][32];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4;
    for (unsigned half = 0; half < 2; ++half) {
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned k = 16 * half + 4 * (lane % 4) + i;
        a[g][k] = byte(in[2 * half], i);
        a[g + 8][k] = byte(in[2 * half + 1], i);
        b[g][k] = byte(in[4 + half], i);
      }
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      // Each signed product fits int. Unsigned addition implements the
      // non-saturating instruction's low 32 bits without signed overflow.
      uint32_t sum = lanes[lane]->in[6 + j];
      for (unsigned k = 0; k < 32; ++k) sum += uint32_t(a[row][k] * b[col][k]);
      lanes[lane]->out[j] = sum;
    }
  }
}

inline bool valid(const void* ptr) { return ptr && uintptr_t(ptr) % 4 == 0; }

}  // namespace s8_detail

// One call per lane. All operands are captured before D is written, so D may alias C.
inline void mma_s8(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur) stop("mma_s8 outside a running fiber");
  if (!s8_detail::valid(d) || !s8_detail::valid(a) || !s8_detail::valid(b) || !s8_detail::valid(c))
    stop("mma_s8 needs aligned nonnull fragments");
  uint32_t in[10];
  memcpy(in, a, 16);
  memcpy(in + 4, b, 8);
  memcpy(in + 6, c, 16);
  memcpy(d, warp_op(s8_detail::warp, in, 10).out, 16);
}

// K03 batch uses the same accumulator for both columns of each row.
inline void mma_m16n8k32_s8s8(int d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, int c_lo, int c_hi) {
  const uint32_t b[2] = {b0, b1};
  const int c[4] = {c_lo, c_lo, c_hi, c_hi};
  mma_s8(d, a, b, c);
}

}  // namespace emu
#endif
