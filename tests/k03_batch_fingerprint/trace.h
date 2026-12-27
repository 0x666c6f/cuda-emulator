// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mma_s8.h"

namespace k03_probe {
// The child owns one mapping per launch. The parent can inspect it after SIGABRT.
struct Tape {
  unsigned char before[128], weights[4 * 192 * 296], gap1[128];
  uint16_t x[4 * 6144];
  unsigned char gap2[128];
  float parts[32 * 16 * 2304];
  unsigned char gap3[128];
  float y[4 * 64];
  unsigned char after[128];
  uint32_t records[4][12][32][48][14];
};
inline Tape* tape;
inline unsigned calls[4][12][32];

// Called immediately after the original binding. Read the actual operand
// exchange, not local variables that a bad binding could have reordered.
inline void observe(const int d[4]) {
  const auto& b = emu::B;
  const auto* f = b.cur;
  if (!f || f->fn != emu::s8_detail::warp || b.grid.x != 4 || b.grid.y != 2 || b.grid.z != 1 || b.dims.x != 192)
    emu::stop("unexpected K03 fingerprint launch");
  const unsigned tile = b.idx.x, split = b.idx.y * 6 + f->tid.x / 32, lane = f->tid.x % 32;
  unsigned& next = calls[tile][split][lane];
  if (next >= 48) emu::stop("extra K03 instruction");
  uint32_t* row = tape->records[tile][split][lane][next++];
  memcpy(row, f->lane.in, 40); // A[4], B[2], C[4]
  memcpy(row + 10, d, 16);
}
} // namespace k03_probe
