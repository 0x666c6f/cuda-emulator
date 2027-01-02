// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_PACKED_HALF_FP46_H
#define CUDA_EMULATOR_PTX_PACKED_HALF_FP46_H

#include <type_traits>
#include "small_float.h"

namespace emu::ptx {

template <unsigned Exponent, unsigned Fraction, bool Bfloat, bool Relu>
inline auto pack_half_fp46(uint32_t source) {
  constexpr small_float::Format format{Exponent, Fraction};
  constexpr unsigned sign = 1u << (Exponent + Fraction);
  constexpr unsigned stride = Exponent + Fraction == 3 ? 4 : 8;

  const auto lane = [=](uint16_t bits) -> unsigned {
    const unsigned code = small_float::narrow<Bfloat ? 8 : 5, Bfloat ? 7 : 10>(
        bits, format, cudaRoundNearest);
    // The target has no NaNs. Narrowing maps either sign of NaN to the
    // positive finite endpoint before ReLU discards negative lane values.
    if constexpr (Relu) return code & sign ? 0u : code;
    return code;
  };
  using Packed = std::conditional_t<stride == 4, uint8_t, uint16_t>;
  return Packed((lane(uint16_t(source >> 16)) << stride) | lane(uint16_t(source)));
}

}  // namespace emu::ptx
#endif
