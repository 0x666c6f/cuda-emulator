// SPDX-License-Identifier: Apache-2.0
// Opt-in add.rn.bf16x2 on raw register bits. Keep subnormals.
#ifndef CUDA_EMU_ADD_BF16X2_H
#define CUDA_EMU_ADD_BF16X2_H

#include <stdint.h>

namespace emu {
namespace bf16_add_detail {

constexpr uint16_t lane(uint16_t a, uint16_t b) {
  // Put the larger magnitude first. The exact sum has its sign unless it cancels.
  if ((a & 0x7fff) < (b & 0x7fff)) {
    const uint16_t tmp = a;
    a = b;
    b = tmp;
  }
  const unsigned x = a & 0x7fff, y = b & 0x7fff;
  const unsigned sign = a & 0x8000;
  const bool subtract = (a ^ b) & 0x8000;
  if (x > 0x7f80 || (y == 0x7f80 && subtract)) return 0x7fff;
  if (x == 0x7f80) return a;
  if (x == y && subtract) return 0;
  if (!y) return a;  // includes -0 + -0

  const unsigned ex = x < 128 ? 1 : x >> 7;
  const unsigned ey = y < 128 ? 1 : y >> 7;
  const unsigned gap = ex - ey;
  // At a power of two the lower midpoint can be just 1/4 unit away.
  // With a gap of ten or more the smaller term is at most 255/1024 unit.
  if (gap >= 10) return a;
  const unsigned mx = x < 128 ? x : 128 + (x & 127);
  const unsigned my = y < 128 ? y : 128 + (y & 127);
  const unsigned aligned = mx << gap;
  const unsigned sum = subtract ? aligned - my : aligned + my;
  // sum is exact in units of 2^(ey-134). Normalize before the only rounding.
  unsigned exp = ey, m = sum;
  while (m < 128 && exp > 1) {
    m <<= 1;
    --exp;
  }
  if (m >= 256) {
    unsigned shift = 0;
    while ((sum >> shift) >= 256) ++shift;
    m = sum >> shift;
    exp += shift;
    const unsigned remainder = sum - (m << shift), half = 1u << (shift - 1);
    if (remainder > half || (remainder == half && (m & 1))) ++m;
  }
  // m can be 256 after rounding. Adding it carries into the next exponent.
  const unsigned code = ((exp - 1) << 7) + m;
  return uint16_t(sign | (code >= 0x7f80 ? 0x7f80 : code));
}

}  // namespace bf16_add_detail

constexpr uint32_t add_rn_bf16x2(uint32_t a, uint32_t b) {
  return uint32_t(bf16_add_detail::lane(uint16_t(a), uint16_t(b))) |
         (uint32_t(bf16_add_detail::lane(uint16_t(a >> 16), uint16_t(b >> 16))) << 16);
}

}  // namespace emu
#endif
