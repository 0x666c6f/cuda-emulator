// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_CVT_F64_SHORT_H
#define CUDA_EMULATOR_PTX_CVT_F64_SHORT_H

#include "rounding.h"

namespace emu::ptx {

template <int Fraction>
struct ShortFloat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Fraction, E = 15 - M;
};

template <int Fraction, rounding::Mode Mode, bool Saturate>
inline uint16_t narrow_double(double x) {
  using Dest = ShortFloat<Fraction>;
  constexpr uint16_t inf = ((1u << Dest::E) - 1) << Fraction;
  constexpr uint16_t one = ((1u << (Dest::E - 1)) - 1) << Fraction;
  const auto n = rounding::number<rounding::F64>(x);
  uint16_t result;
  if (n.kind == rounding::Number::nan) {
    if constexpr (Saturate) return 0;
    const uint64_t word = bits<uint64_t>(x);
    const auto payload = (word >> (52 - Fraction)) & ((1u << Fraction) - 1);
    result = (uint16_t(n.negative) << 15) | inf | (1u << (Fraction - 1)) | payload;
  } else if (n.kind == rounding::Number::infinite) {
    result = rounding::special<Dest>(n.negative, true);
  } else {
    result = rounding::rounded<Dest, Mode>(n.negative, n.m, n.e);
  }
  if constexpr (Saturate) {
    if (result & 0x8000u) return 0;
    if (result > one) return one;
  }
  return result;
}

}  // namespace emu::ptx
#endif
