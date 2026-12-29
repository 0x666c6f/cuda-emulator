// SPDX-License-Identifier: Apache-2.0
// Opt-in PTX packed conversions. The low nibble corresponds to the low binary16.
#ifndef CUDA_EMU_E2M1X2_H
#define CUDA_EMU_E2M1X2_H

#include <stdint.h>

namespace emu {
namespace e2m1_detail {

constexpr uint32_t expand(uint32_t code) {
  const uint32_t sign = (code & 8u) << 12;
  const uint32_t m = code & 7u;
  // Magnitudes 0 and 1 encode zero and 1/2. Normal codes bias the exponent
  // by 14 more in binary16 and move the fraction to bit 9.
  return sign | (m == 0 ? 0u : m == 1 ? 0x3800u : (28u + m) << 9);
}

constexpr uint32_t narrow(uint16_t half) {
  const uint32_t m = half & 0x7fffu;
  if (m > 0x7c00u) return 7u;  // satfinite maps either sign of NaN to +6
  // Binary16 magnitudes are ordered as unsigned integers. Cross each exact
  // midpoint at equality only if the upper code is even. Infinity reaches 7.
  const unsigned code = (m > 0x3400u) + (m >= 0x3a00u) + (m > 0x3d00u) +
                        (m >= 0x3f00u) + (m > 0x4100u) + (m >= 0x4300u) + (m > 0x4500u);
  return ((half & 0x8000u) >> 12) | code;
}

// Nonnegative binary32 encodings increase with value up to infinity.
// Keep all 23 fraction bits. At equality choose the even endpoint.
constexpr uint32_t narrow_f32(uint32_t bits) {
  const uint32_t m = bits & 0x7fffffffu;
  if (m > 0x7f800000u) return 7u;  // either sign of NaN maps to +6
  // Midpoints: 1/4, 3/4, 5/4, 7/4, 5/2, 7/2, 5.
  const unsigned code = (m > 0x3e800000u) + (m >= 0x3f400000u) + (m > 0x3fa00000u) +
                        (m >= 0x3fe00000u) + (m > 0x40200000u) + (m >= 0x40600000u) +
                        (m > 0x40a00000u);
  return ((bits >> 28) & 8u) | code;
}

}  // namespace e2m1_detail

// cvt.rn.f16x2.e2m1x2
constexpr uint32_t cvt_rn_f16x2_e2m1x2(uint8_t packed) {
  return e2m1_detail::expand(packed & 15u) | (e2m1_detail::expand(packed >> 4) << 16);
}

// cvt.rn.satfinite.e2m1x2.f16x2
constexpr uint8_t cvt_rn_satfinite_e2m1x2_f16x2(uint32_t packed) {
  return uint8_t(e2m1_detail::narrow(uint16_t(packed)) |
                 (e2m1_detail::narrow(uint16_t(packed >> 16)) << 4));
}

// cvt.rn.satfinite.e2m1x2.f32 d, a, b; raw binary32 words in PTX source order.
constexpr uint8_t cvt_rn_satfinite_e2m1x2_f32(uint32_t a, uint32_t b) {
  return uint8_t((e2m1_detail::narrow_f32(a) << 4) | e2m1_detail::narrow_f32(b));
}

}  // namespace emu
#endif
