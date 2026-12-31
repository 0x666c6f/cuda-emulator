// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_FP32_HALF_PAIR_RN_H
#define CUDA_EMULATOR_PTX_FP32_HALF_PAIR_RN_H

#include "rounding.h"

namespace emu::ptx {

template <bool Bfloat>
struct PackedHalfRnFormat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Bfloat ? 7 : 10, E = Bfloat ? 8 : 5;
};

template <bool Bfloat, bool Relu, bool Sat>
inline uint32_t fp32_half_pair_rn(float high, float low) {
  constexpr uint16_t infinity = Bfloat ? 0x7f80 : 0x7c00;
  const auto lane = [=](float value) -> uint32_t {
    const auto number = rounding::number<rounding::F32>(value);
    if (number.kind == rounding::Number::nan) return 0x7fff;
    if constexpr (Relu) {
      if (number.negative) return 0;
    }
    const auto result = number.kind == rounding::Number::infinite
        ? uint16_t(infinity | (number.negative ? 0x8000 : 0))
        : rounding::rounded<PackedHalfRnFormat<Bfloat>, rounding::rn>(
              number.negative, number.m, number.e);
    if constexpr (Sat) {
      if ((result & 0x7fffu) == infinity) return result - 1u;
    }
    return result;
  };
  return (lane(high) << 16) | lane(low);
}

}  // namespace emu::ptx
#endif
