// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mma_s8.h"

namespace k03_probe {
// One launch per process. Before the first scratch reuse a single warp runs
// groups of three instructions (ones and two pairs of rows). Observe only
// returned registers. No lane waits here, and no shared word is touched.
inline void observe(const int d[4]) {
  static unsigned calls[32]{}, checked = 0;
  const unsigned lane = emu::B.cur->tid.x % 32;
  const bool ones = calls[lane]++ % 3 == 0;
  // 0x3c weights give sixteen 12s and sixteen 3s in either row.
  // The repeated zero-point byte selects 12 for even groups and 3 for odd.
  const int sum = (lane / 4) % 2 ? 144 : -144;
  // For BF16 0x3f3f the significand is 191. The signed radix-256
  // coefficients of 191 * 2^22 are 0, 0, -64, 48, after bias removal.
  constexpr int pairs[] = {0, 0, -64, 48};
  const int expected = ones ? sum : 0x4b400000 + sum * pairs[lane % 4];
  for (int j = 0; j < 4; ++j)
    if (d[j] != expected) emu::stop("K03 s8 register mismatch");
  if (++checked == 3 * 32) fprintf(stderr, "K03 s8 first group: 384 registers checked\n");
}
} // namespace k03_probe
