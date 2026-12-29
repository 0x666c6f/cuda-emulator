// SPDX-License-Identifier: Apache-2.0
// Packed E5M2 on raw words. Include explicitly, outside API 1.
#ifndef CUDA_EMU_E5M2X2_H
#define CUDA_EMU_E5M2X2_H

#include <stdint.h>

namespace emu {
namespace e5m2_detail {

constexpr uint32_t narrow_half(uint32_t x) {
  const uint32_t m = x & 0x7fffu;
  if (m > 0x7c00u) return 0x7fu;
  // Same exponent bias and range. Drop eight fraction bits with ties to even.
  const uint32_t code = (m + 127 + ((m >> 8) & 1)) >> 8;
  return ((x >> 8) & 128u) | (code > 123 ? 123 : code);
}

constexpr uint32_t narrow_float(uint32_t x) {
  const uint32_t m = x & 0x7fffffffu, sign = (x >> 24) & 128u;
  if (m > 0x7f800000u) return 0x7fu;  // chosen host NaN
  if (m >= 0x47600000u) return sign | 123u;  // 57344 through infinity
  if (m <= 0x37000000u) return sign;  // half of the smallest subnormal
  const uint32_t e = m >> 23, mant = (m & 0x7fffffu) | 0x800000u;
  // Below 2^-14 count in units of 2^-16. Otherwise retain three
  // significand bits. A carry naturally reaches the next exponent.
  const uint32_t shift = e < 113 ? 134 - e : 21;
  const uint32_t base = e < 113 ? 0 : (e - 113) * 4;
  const uint32_t whole = mant >> shift;
  const uint32_t rem = mant - (whole << shift), mid = 1u << (shift - 1);
  return sign | (base + whole + (rem > mid || (rem == mid && (whole & 1))));
}

constexpr uint32_t expand(uint32_t x) {
  return (x & 127u) > 124 ? 0x7fffu : x << 8;
}

}  // namespace e5m2_detail

// Instruction order: a supplies the high byte, b the low byte.
constexpr uint16_t cvt_rn_satfinite_e5m2x2_f32(uint32_t a, uint32_t b) {
  return uint16_t((e5m2_detail::narrow_float(a) << 8) | e5m2_detail::narrow_float(b));
}

constexpr uint16_t cvt_rn_satfinite_e5m2x2_f16x2(uint32_t x) {
  return uint16_t((e5m2_detail::narrow_half(x >> 16) << 8) | e5m2_detail::narrow_half(x & 65535u));
}

constexpr uint32_t cvt_rn_f16x2_e5m2x2(uint16_t x) {
  return (e5m2_detail::expand(x >> 8) << 16) | e5m2_detail::expand(x & 255u);
}

}  // namespace emu
#endif
