/* mxf4_emu.h — the MXFP4 device instruction on the CPU.
 *
 * What an operand register holds is written here from CUTLASS's sm120 traits, not from the text of
 * the PTX ISA: a kernel whose maps come from that text shows a mistake in either as a difference. */
#ifndef CUDA_EMU_MXF4_EMU_H
#define CUDA_EMU_MXF4_EMU_H

#include "cuda_emu.h"

namespace p1 {

/* Mode 0 adds the two exact 32-product sums in FP64, adds C in FP64, then converts to FP32.
 * Either FP64 addition can round. Mode 1 starts at C and adds each product in K order in FP32.
 */
extern thread_local int emu_rounding; /* a test sets it for itself; each call reads it */

/* An E2M1 code in halves. */
inline int e2m1_halves(uint32_t c) {
  static const int8_t mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}

/* mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 with the
 * selectors {BYTE_A, THREAD_A}, {BYTE_B, THREAD_B}. Operands of a lane: c[4], a[4], b[2], scale a, scale b.
 *
 * Element v of register r of thread t, CUTLASS include/cute/atom/mma_traits_sm120.hpp (BSD-3), 16×8×64:
 *   A  Shape ((4, 8), (8, 2, 2))  Stride ((128, 1), (16, 8, 512))  index = m + 16 k
 *   B  Shape ((4, 8), (8, 2))     Stride ((64, 1), (8, 256))       index = n + 8 k
 *   scale A  Shape (2, 2, 8)      Stride (8, 0, 1)                 index = m
 *   scale B  Shape (4, 8)         Stride (0, 1)                    index = n */
/* In the library, for the reason at the exchanges of cuda_emu.h: one function for each of the 32 selectors, and one sum behind them. The library has no
 * emu_rounding: a lane brings the one of its caller as the last operand, and lanes that bring two different ones stop. */
template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void mxf4_exchange(emu::Lane* const l[32]);

template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void mma_mxf4_fragments(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb) {
  static_assert((BYTE_A == 0 || BYTE_A == 2) && THREAD_A < 2 && (BYTE_B == 0 || BYTE_B == 2) && THREAD_B < 4, "selectors of scale_vec::2X");
  if (!emu::B.cur || emu::B.cur->state != emu::RUN) emu::stop("MXFP4 outside a running lane");
  uint32_t in[13];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  in[10] = sa;
  in[11] = sb;
  in[12] = (uint32_t)emu_rounding;
  memcpy(c, emu::warp_op(mxf4_exchange<BYTE_A, THREAD_A, BYTE_B, THREAD_B>, in, 13).out, 16);
}

inline void ldmatrix_x4(uint32_t r[4], const void* p) { emu::ldmatrix_x4(r, p); }
inline void cp_async8(void* dst, const void* src) { emu::copy_async(dst, src, 8u); }

}  // namespace p1

namespace emu {

/* Same fragments and scale selectors as p1::mma_mxf4_fragments, with the integer sum
 * of tensor_sum.h across all 64 products. A CPU choice, independent of p1::emu_rounding.
 * Each selector has a distinct warp callback in the library. Outside API 1. */
template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void mxf4_cut25_warp(Lane* const l[32]);

template <uint32_t BYTE_A = 0, uint32_t THREAD_A = 0, uint32_t BYTE_B = 0, uint32_t THREAD_B = 0>
void mma_mxf4_cut25(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb) {
  static_assert((BYTE_A == 0 || BYTE_A == 2) && THREAD_A < 2 && (BYTE_B == 0 || BYTE_B == 2) && THREAD_B < 4, "selectors of scale_vec::2X");
  running_lane();
  uint32_t in[12];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  in[10] = sa;
  in[11] = sb;
  memcpy(c, warp_op(mxf4_cut25_warp<BYTE_A, THREAD_A, BYTE_B, THREAD_B>, in, 12).out, 16);
}

}  // namespace emu

#endif
