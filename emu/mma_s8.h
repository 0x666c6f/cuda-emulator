// SPDX-License-Identifier: Apache-2.0
// Opt in by including this header. Only mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
#ifndef CUDA_EMU_MMA_S8_H
#define CUDA_EMU_MMA_S8_H

#include "mma_int.h"

namespace emu {

// One call per lane. All operands are captured before D is written, so D may alias C.
inline void mma_s8(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  int_detail::issue<8, true>(d, a, b, c, "mma_s8 outside a running fiber", "mma_s8 needs aligned nonnull fragments");
}

// The same accumulator for both columns of each row.
inline void mma_m16n8k32_s8s8(int d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, int c_lo, int c_hi) {
  const uint32_t b[2] = {b0, b1};
  const int c[4] = {c_lo, c_lo, c_hi, c_hi};
  mma_s8(d, a, b, c);
}

}  // namespace emu
#endif
