// SPDX-License-Identifier: Apache-2.0
// The two integer `mma` forms of Sparkplug's k03_linear.cu, for this test only:
//   mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32   Bits = 4
//   mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32   Bits = 8
// with the operands of the kernel file's own wrappers, whose C is zero.
#ifndef K03_INT_MMA_H
#define K03_INT_MMA_H

#include "cuda_emu.h"

namespace k03_int_mma {
// PTX ISA 9.5, 9.7.16.5: "Integer MMA Operation m16n8k32 / m16n8k64". A register holds 32 / Bits elements, the first in
// the low bits. Lane 4g + t has rows g and g + 8 of A, column g of B, and columns 2t and 2t + 1 of D.
template <unsigned Bits>
void warp(emu::Lane* const lanes[32]) {
  constexpr unsigned kEach = 32u / Bits, kHalf = 4u * kEach;
  int a[16][2u * kHalf], b[2u * kHalf][8];
  for (unsigned lane = 0; lane < 32u; lane++) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4u, t = lane % 4u;
    for (unsigned half = 0; half < 2u; half++) {
      for (unsigned i = 0; i < kEach; i++) {
        const unsigned k = half * kHalf + t * kEach + i, up = 32u - Bits * (i + 1u);
        a[g][k] = (int)(in[2u * half] << up >> (32u - Bits));
        a[g + 8u][k] = (int)(in[2u * half + 1u] << up >> (32u - Bits));
        b[k][g] = (int)(in[4u + half] << up) >> (32u - Bits);
      }
    }
  }
  for (unsigned lane = 0; lane < 32u; lane++) {
    for (unsigned j = 0; j < 4u; j++) {
      int sum = 0; // at most 32 * 255 * 128: without a C there is nothing to wrap
      for (unsigned k = 0; k < 2u * kHalf; k++) sum += a[lane / 4u + j / 2u * 8u][k] * b[k][lane % 4u * 2u + j % 2u];
      lanes[lane]->out[j] = (uint32_t)sum;
    }
  }
}

template <unsigned Bits>
void mma(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  static_assert(Bits == 4u || Bits == 8u, "u4 s4 or u8 s8");
  if (!emu::B.cur) emu::stop("an integer mma outside a running fiber");
  const uint32_t in[6] = {a0, a1, a2, a3, b0, b1};
  memcpy(d, emu::warp_op(warp<Bits>, in, 6).out, 16);
}
}  // namespace k03_int_mma
#endif
