// SPDX-License-Identifier: Apache-2.0
// Packed scale conversions on raw register bits. No implicit floating-point conversions.
#ifndef CUDA_EMU_UE8M0X2_H
#define CUDA_EMU_UE8M0X2_H

#include <stdint.h>

namespace emu {
namespace ue8m0_detail {

// Aligned BF16 bits and binary32 bits have the same exponent field.
constexpr uint32_t encode(uint32_t bits, bool up, bool sat) {
  const uint32_t x = bits & 0x7fffffffu;
  if (x > 0x7f800000u) return 255;
  if (x <= 0x00400000u) return 0;  // 2^-127 and all smaller magnitudes
  const uint32_t code = (x >> 23) + (up && (x & 0x007fffffu));
  return sat && code == 255 ? 254 : code;
}

constexpr uint16_t pack(uint32_t high, uint32_t low, bool up, bool sat) {
  return uint16_t((encode(high, up, sat) << 8) | encode(low, up, sat));
}

constexpr uint32_t expand(uint32_t x) {
  // Use the CUDA host convention for the quiet NaN encoding.
  return x == 255 ? 0x7fffu : x == 0 ? 0x0040u : x << 7;
}

}  // namespace ue8m0_detail

// PTX operand order: first FP32 word supplies the high byte.
constexpr uint16_t cvt_rz_ue8m0x2_f32(uint32_t a, uint32_t b) {
  return ue8m0_detail::pack(a, b, false, false);
}
constexpr uint16_t cvt_rp_ue8m0x2_f32(uint32_t a, uint32_t b) {
  return ue8m0_detail::pack(a, b, true, false);
}
constexpr uint16_t cvt_rz_satfinite_ue8m0x2_f32(uint32_t a, uint32_t b) {
  return ue8m0_detail::pack(a, b, false, true);
}
constexpr uint16_t cvt_rp_satfinite_ue8m0x2_f32(uint32_t a, uint32_t b) {
  return ue8m0_detail::pack(a, b, true, true);
}

// BF16 halfwords and UE8M0 bytes retain their low/high positions.
constexpr uint16_t cvt_rz_ue8m0x2_bf16x2(uint32_t x) {
  return ue8m0_detail::pack(x & 0xffff0000u, x << 16, false, false);
}
constexpr uint16_t cvt_rp_ue8m0x2_bf16x2(uint32_t x) {
  return ue8m0_detail::pack(x & 0xffff0000u, x << 16, true, false);
}
constexpr uint16_t cvt_rz_satfinite_ue8m0x2_bf16x2(uint32_t x) {
  return ue8m0_detail::pack(x & 0xffff0000u, x << 16, false, true);
}
constexpr uint16_t cvt_rp_satfinite_ue8m0x2_bf16x2(uint32_t x) {
  return ue8m0_detail::pack(x & 0xffff0000u, x << 16, true, true);
}

constexpr uint32_t cvt_rn_bf16x2_ue8m0x2(uint16_t x) {
  return (ue8m0_detail::expand(x >> 8) << 16) | ue8m0_detail::expand(x & 255u);
}

}  // namespace emu
#endif
