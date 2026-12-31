// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_CVT_SHORT_CROSS_H
#define CUDA_EMULATOR_PTX_CVT_SHORT_CROSS_H

#include "rounding.h"

namespace emu::ptx {

template <int Fraction>
struct CrossShort {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Fraction, E = 15 - M;
};

template <int Fraction, rounding::Mode Mode>
inline uint16_t cross_short(uint16_t word) {
  using Dest = CrossShort<Fraction>;
  using Src = CrossShort<Fraction == 10 ? 7 : 10>;
  const auto value = rounding::number<Src>(word);
  if (value.kind == rounding::Number::nan) return 0x7fffu;
  if (value.kind == rounding::Number::infinite)
    return rounding::special<Dest>(value.negative, true);
  return rounding::rounded<Dest, Mode>(value.negative, value.m, value.e);
}

}  // namespace emu::ptx
#endif
