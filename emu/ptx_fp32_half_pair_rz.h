// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_FP32_HALF_PAIR_RZ_H
#define CUDA_EMULATOR_PTX_FP32_HALF_PAIR_RZ_H

#include "rounding.h"

namespace emu::ptx {

struct PackedHalfRzFormat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 10, E = 5;
};

template <bool Bfloat, bool Relu, bool Sat>
inline uint32_t fp32_half_pair_rz(float high, float low) {
  constexpr uint16_t infinity = Bfloat ? 0x7f80 : 0x7c00;
  const auto lane = [=](float value) -> uint32_t {
    const auto word = bits<uint32_t>(value);
    const auto magnitude = word & 0x7fffffffu;
    const bool negative = (word >> 31) != 0;
    if (magnitude > 0x7f800000u) return 0x7fff;
    if constexpr (Relu) {
      if (negative) return 0;
    }
    if (magnitude == 0x7f800000u)
      return (negative ? 0x8000u : 0u) | (Sat ? infinity - 1u : infinity);
    if constexpr (Bfloat) {
      return word >> 16;
    } else {
      const auto number = rounding::number<rounding::F32>(value);
      return rounding::rounded<PackedHalfRzFormat, rounding::rz>(
          number.negative, number.m, number.e);
    }
  };
  return (lane(high) << 16) | lane(low);
}

}  // namespace emu::ptx
#endif
