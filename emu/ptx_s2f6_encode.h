// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_S2F6_ENCODE_H
#define CUDA_EMULATOR_PTX_S2F6_ENCODE_H

#include "rounding.h"

namespace emu::ptx {

template <bool Relu>
inline uint8_t s2f6_encode_lane(float value) {
  const auto raw = bits<uint32_t>(value);
  const auto magnitude = raw & 0x7fffffffu;
  const bool negative = (raw >> 31) != 0;
  if (magnitude > 0x7f800000u) return 127;  // Canonical endpoint for NaN.
  if constexpr (Relu) {
    if (negative) return 0;
  }
  if (magnitude >= 0x40000000u) return negative ? 128 : 127;

  const auto number = rounding::number<rounding::F32>(value);
  const unsigned shift = unsigned(-number.e - 6);
  if (shift > 24) return 0;
  const auto sig = uint32_t(number.m);
  unsigned kept = sig >> shift;
  const unsigned tail = sig - (kept << shift), midpoint = 1u << (shift - 1);
  kept += rounding::up(negative, (kept & 1) != 0, tail, midpoint, rounding::rn);
  if (negative) return uint8_t(-kept);
  return uint8_t(kept < 127 ? kept : 127);
}

template <bool Relu>
inline uint16_t s2f6_encode(float high, float low) {
  return uint16_t((uint16_t(s2f6_encode_lane<Relu>(high)) << 8) | s2f6_encode_lane<Relu>(low));
}

template <bool Relu>
inline uint16_t s2f6_encode(uint32_t source) {
  return s2f6_encode<Relu>(bits<float>(source & 0xffff0000u), bits<float>(source << 16));
}

}  // namespace emu::ptx
#endif
