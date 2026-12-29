// SPDX-License-Identifier: Apache-2.0
// Opt in by including this header. Three integer products of a 16 x K and a K x 8 matrix, with an addend of 32 bits:
//   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32   emu::mma_s8, in mma_s8.h
//   mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32   emu::mma_u8s8
//   mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32   emu::mma_u4s4
#ifndef CUDA_EMU_MMA_INT_H
#define CUDA_EMU_MMA_INT_H

#include "cuda_emu.h"

namespace emu {
namespace int_detail {

// Element i of a register, the first in the low bits.
template <unsigned BITS, bool SIGNED>
inline int element(uint32_t word, unsigned i) {
  const int bits = word >> (BITS * i) & ((1u << BITS) - 1);
  return SIGNED && bits >= 1 << (BITS - 1) ? bits - (1 << BITS) : bits;
}

// PTX 9.5 section 9.7.16.5.10. Registers alternate A row halves before
// advancing by half of K. Each group of four lanes supplies one B column.
template <unsigned BITS, bool SIGNED_A>
void warp(Lane* const lanes[32]) {
  constexpr unsigned kEach = 32 / BITS, kHalf = 4 * kEach;
  int a[16][2 * kHalf], b[8][2 * kHalf];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4;
    for (unsigned half = 0; half < 2; ++half) {
      for (unsigned i = 0; i < kEach; ++i) {
        const unsigned k = kHalf * half + kEach * (lane % 4) + i;
        a[g][k] = element<BITS, SIGNED_A>(in[2 * half], i);
        a[g + 8][k] = element<BITS, SIGNED_A>(in[2 * half + 1], i);
        b[g][k] = element<BITS, true>(in[4 + half], i);
      }
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      // Each product fits int. Unsigned addition implements the
      // non-saturating instruction's low 32 bits without signed overflow.
      uint32_t sum = lanes[lane]->in[6 + j];
      for (unsigned k = 0; k < 2 * kHalf; ++k) sum += uint32_t(a[row][k] * b[col][k]);
      lanes[lane]->out[j] = sum;
    }
  }
}
// In the library, for the reason at the exchanges of cuda_emu.h.
extern template void warp<8, true>(Lane* const lanes[32]);
extern template void warp<8, false>(Lane* const lanes[32]);
extern template void warp<4, false>(Lane* const lanes[32]);

inline bool valid(const void* ptr) { return ptr && uintptr_t(ptr) % 4 == 0; }

// One call per lane. The lane is asked for before an operand is read, and all operands are captured before D is written, so D may alias C.
template <unsigned BITS, bool SIGNED_A>
inline void issue(int* d, const uint32_t* a, const uint32_t* b, const int* c, const char* no_lane, const char* no_fragment) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur || B.cur->state != RUN) stop(no_lane);
  if (!valid(d) || !valid(a) || !valid(b) || !valid(c)) stop(no_fragment);
  uint32_t in[10];
  memcpy(in, a, 16);
  memcpy(in + 4, b, 8);
  memcpy(in + 6, c, 16);
  memcpy(d, warp_op(warp<BITS, SIGNED_A>, in, 10).out, 16);
}

}  // namespace int_detail

inline void mma_u8s8(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  int_detail::issue<8, false>(d, a, b, c, "mma_u8s8 outside a running fiber", "mma_u8s8 needs aligned nonnull fragments");
}
inline void mma_u4s4(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  int_detail::issue<4, false>(d, a, b, c, "mma_u4s4 outside a running fiber", "mma_u4s4 needs aligned nonnull fragments");
}

}  // namespace emu
#endif
