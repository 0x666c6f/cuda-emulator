// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_CVT_FP6_SCALED_H
#define CUDA_EMULATOR_PTX_CVT_FP6_SCALED_H

#include "rounding.h"

namespace emu::ptx {

struct Fp6ScaledBfloat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 7, E = 8;
};

template <int Fraction, bool Relu, bool Sat>
inline uint32_t expand_scaled_fp6_lane(uint32_t code, uint32_t scale) {
  constexpr int bias = Fraction == 3 ? 1 : 3;
  const bool negative = code & 32u;
  if (scale == 255) return 0x7fffu;
  if (Relu && negative) return 0;
  const uint32_t magnitude = code & 31u;
  const uint32_t field = magnitude >> Fraction;
  const uint32_t unit = 1u << Fraction;
  const uint32_t significand = (magnitude & (unit - 1)) + (field ? unit : 0);
  const int power = int(field ? field : 1) - bias - Fraction + int(scale) - 127;
  const uint16_t rounded = rounding::rounded<Fp6ScaledBfloat, rounding::rn>(negative, significand, power);
  if (Sat && (rounded & 0x7fffu) == 0x7f80u) return (rounded & 0x8000u) | 0x7f7fu;
  return rounded;
}

template <int Fraction, bool Relu, bool Sat>
inline uint32_t expand_scaled_fp6(uint16_t packed, uint16_t scales) {
  if (packed & 0xc0c0u) stop("PTX scaled FP6 conversion requires zero padding bits");
  const uint32_t low = expand_scaled_fp6_lane<Fraction, Relu, Sat>(packed & 63u, scales & 255u);
  const uint32_t high = expand_scaled_fp6_lane<Fraction, Relu, Sat>(packed >> 8, scales >> 8);
  return (high << 16) | low;
}

}  // namespace emu::ptx
#endif
