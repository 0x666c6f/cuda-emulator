// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_FP32_FP46_H
#define CUDA_EMULATOR_PTX_FP32_FP46_H

#include <cstring>
#include <type_traits>
#include "small_float.h"

namespace emu::ptx {

template <unsigned Exponent, unsigned Fraction, bool Relu>
inline auto fp32_to_fp46_pair(float high, float low) {
  constexpr small_float::Format format{Exponent, Fraction};
  constexpr unsigned sign = 1u << (Exponent + Fraction);
  constexpr unsigned stride = Exponent + Fraction == 3 ? 4 : 8;

  const auto narrow = [=](float src) -> unsigned {
    uint32_t bits;
    std::memcpy(&bits, &src, sizeof bits);
    // The target has no NaN encoding. Conversion first maps NaNs to
    // the positive finite endpoint, including negative-sign input NaNs.
    const unsigned code = small_float::narrow<8, 23>(bits, format, cudaRoundNearest);
    if constexpr (Relu) return code & sign ? 0u : code;
    return code;
  };
  using Packed = std::conditional_t<stride == 4, uint8_t, uint16_t>;
  return Packed((narrow(high) << stride) | narrow(low));
}

}  // namespace emu::ptx
#endif
