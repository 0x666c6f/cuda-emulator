// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_CVT_S2F6_SCALED_H
#define CUDA_EMULATOR_PTX_CVT_S2F6_SCALED_H

#include "rounding.h"

namespace emu::ptx {

template <bool Relu>
inline uint32_t scaled_s2f6_lane(uint32_t word, uint32_t scale) {
  const uint32_t mag = word & 0x7fffffffu;
  if (scale == 255 || mag > 0x7f800000u) return 127;
  const bool negative = word >> 31;
  if (Relu && negative) return 0;
  const auto value = rounding::number<rounding::F32>(bits<float>(word));
  if (value.kind == rounding::Number::infinite) return negative ? 128 : 127;

  // Units of S2F6 are 2^-6. Divide by the lane's 2^(scale-127)
  // before nearest-even rounding, retaining the FP32 significand intact.
  const int shift = int(scale) - 133 - value.e;
  uint32_t rounded = 0;
  if (value.m) {
    if (shift <= 0) rounded = 128;  // A nonzero normal significand is then already beyond the S2F6 range.
    else if (shift <= 24) {
      const auto m = uint32_t(value.m);
      const uint32_t kept = m >> shift;
      const uint32_t half = 1u << (shift - 1);
      const uint32_t rest = m & ((1u << shift) - 1);
      rounded = kept + (rest > half || (rest == half && (kept & 1u)));
    }
  }
  if (negative) return (0u - (rounded > 128 ? 128 : rounded)) & 255u;
  return rounded > 127 ? 127 : rounded;
}

template <bool Relu>
inline uint16_t scaled_s2f6(float high, float low, uint16_t scales) {
  return uint16_t((scaled_s2f6_lane<Relu>(bits<uint32_t>(high), scales >> 8) << 8) |
                   scaled_s2f6_lane<Relu>(bits<uint32_t>(low), scales & 255u));
}

template <bool Relu>
inline uint16_t scaled_s2f6(uint32_t packed_bf16, uint16_t scales) {
  return scaled_s2f6<Relu>(bits<float>(packed_bf16 & 0xffff0000u),
                           bits<float>(packed_bf16 << 16), scales);
}

}  // namespace emu::ptx
#endif
