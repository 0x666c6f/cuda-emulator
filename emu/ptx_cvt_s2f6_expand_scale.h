// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_CVT_S2F6_EXPAND_SCALE_H
#define CUDA_EMULATOR_PTX_CVT_S2F6_EXPAND_SCALE_H

#include "rounding.h"

namespace emu::ptx {

struct S2f6ExpandBfloat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 7, E = 8;
};

template <bool Relu, bool Sat>
inline uint32_t expand_scaled_s2f6_lane(uint32_t code, uint32_t scale) {
  if (scale == 255) return 0x7fffu;
  const bool negative = code & 128u;
  if (Relu && negative) return 0;
  const uint32_t magnitude = negative ? 256u - code : code;
  const uint16_t rounded = rounding::rounded<S2f6ExpandBfloat, rounding::rn>(
      negative, magnitude, int(scale) - 133);
  if (Sat && (rounded & 0x7fffu) == 0x7f80u) return (rounded & 0x8000u) | 0x7f7fu;
  return rounded;
}

template <bool Relu, bool Sat>
inline uint32_t expand_scaled_s2f6(uint16_t packed, uint16_t scales) {
  const uint32_t low = expand_scaled_s2f6_lane<Relu, Sat>(packed & 255u, scales & 255u);
  const uint32_t high = expand_scaled_s2f6_lane<Relu, Sat>(packed >> 8, scales >> 8);
  return (high << 16) | low;
}

}  // namespace emu::ptx
#endif
