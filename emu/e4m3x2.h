// SPDX-License-Identifier: Apache-2.0
// Packed E4M3 on raw words. Include explicitly, outside API 1.
#ifndef CUDA_EMU_E4M3X2_H
#define CUDA_EMU_E4M3X2_H

#include <stdint.h>

namespace emu {
namespace e4m3_detail {

// The entire rounding interval from 2^-10 to 448 is normal in both sources.
// Keep the original significand until the one nearest-even decision.
template <unsigned Fraction, unsigned Bias>
constexpr uint32_t narrow(uint32_t x) {
  constexpr uint32_t unit = 1u << Fraction;
  constexpr uint32_t infinity = (2 * Bias + 1) * unit;
  constexpr uint32_t mask = infinity + (unit - 1);
  const uint32_t sign = (x & ~mask) ? 128u : 0u;
  const uint32_t m = x & mask;
  if (m > infinity) return 127;  // chosen CPU NaN
  if (m >= (Bias + 8) * unit + 3 * (unit / 4)) return sign | 126;
  if (m <= (Bias - 10) * unit) return sign;

  const uint32_t e = m >> Fraction, mantissa = unit | (m & (unit - 1));
  // The subnormal grid stays at 2^-9. A carry may reach the next binade.
  const uint32_t floor_exp = Bias - 6;
  const uint32_t shift = Fraction - 3 + (e < floor_exp ? floor_exp - e : 0);
  const uint32_t base = e < floor_exp ? 0 : (e - floor_exp) * 8;
  const uint32_t kept = mantissa >> shift, half = 1u << (shift - 1);
  const uint32_t tail = mantissa - (kept << shift);
  return sign | (base + kept + (tail > half || (tail == half && (kept & 1))));
}

constexpr uint32_t expand(uint32_t x) {
  const uint32_t sign = (x & 128u) << 8, m = x & 127u;
  if (m == 127) return 0x7fff;
  if (m >= 8) return sign | (0x2000u + (m << 7));
  // Multiples of 2^-9, all nonzero ones normal in binary16.
  constexpr uint32_t tiny[] = {0, 0x1800, 0x1c00, 0x1e00, 0x2000, 0x2100, 0x2200, 0x2300};
  return sign | tiny[m];
}

}  // namespace e4m3_detail

// Instruction order. The first FP32 operand supplies the high byte.
constexpr uint16_t cvt_rn_satfinite_e4m3x2_f32(uint32_t a, uint32_t b) {
  return uint16_t((e4m3_detail::narrow<23, 127>(a) << 8) | e4m3_detail::narrow<23, 127>(b));
}

constexpr uint16_t cvt_rn_satfinite_e4m3x2_f16x2(uint32_t x) {
  return uint16_t((e4m3_detail::narrow<10, 15>(x >> 16) << 8) | e4m3_detail::narrow<10, 15>(x & 65535u));
}

constexpr uint32_t cvt_rn_f16x2_e4m3x2(uint16_t x) {
  return (e4m3_detail::expand(x >> 8) << 16) | e4m3_detail::expand(x & 255u);
}

}  // namespace emu
#endif
