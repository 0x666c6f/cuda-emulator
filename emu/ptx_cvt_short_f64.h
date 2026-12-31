// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_CVT_SHORT_F64_H
#define CUDA_EMULATOR_PTX_CVT_SHORT_F64_H

#include "rounding.h"

namespace emu::ptx {

template <int Fraction>
struct ShortF64Source {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Fraction, E = 15 - M;
};

template <int Fraction, bool Sat>
inline double widen_short_f64(uint16_t source) {
  using D = rounding::F64;
  const auto value = rounding::number<ShortF64Source<Fraction>>(source);
  if constexpr (Sat) {
    if (value.negative || value.kind == rounding::Number::nan) return 0.;
    if (source >= 0x3c00u) return 1.;  // Saturation is supported for FP16.
  }
  if (value.kind == rounding::Number::nan) {
    const uint64_t payload = uint64_t(source & ((1u << Fraction) - 1)) << (52 - Fraction);
    return bits<double>((uint64_t(value.negative) << 63) | 0x7ff8000000000000ull | payload);
  }
  if (value.kind == rounding::Number::infinite)
    return rounding::special<D>(value.negative, true);
  return rounding::rounded<D, rounding::rn>(value.negative, value.m, value.e);
}

}  // namespace emu::ptx
#endif
