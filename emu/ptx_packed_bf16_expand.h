// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_PACKED_BF16_EXPAND_H
#define CUDA_EMULATOR_PTX_PACKED_BF16_EXPAND_H

#include "small_float.h"

namespace emu::ptx {

template <unsigned Exponent, unsigned Fraction, bool Relu, bool Satfinite>
inline uint32_t expand_to_bf16_pair(uint16_t input) {
  constexpr small_float::Format format{Exponent, Fraction};
  constexpr unsigned bits = Exponent + Fraction + 1;
  constexpr unsigned mask = (1u << bits) - 1;
  constexpr unsigned sign_bit = 1u << (bits - 1);
  constexpr unsigned stride = bits == 4 ? 4 : 8;

  const auto lane = [=](unsigned raw) -> uint32_t {
    const unsigned code = raw & mask;
    const unsigned magnitude = code & (sign_bit - 1);
    // FP8 NaNs canonicalize before ReLU. The other formats are finite.
    if constexpr (bits == 8) {
      constexpr unsigned finite_max = Exponent == 4 ? 126 : 123;
      if (magnitude > finite_max + unsigned(Exponent == 5)) return 0x7fffu;
    }
    const bool negative = (code & sign_bit) != 0;
    if constexpr (Relu) {
      if (negative) return 0;
    }
    if constexpr (Exponent == 5) {
      if (magnitude == 124)
        return (negative ? 0x8000u : 0u) | (Satfinite ? 0x7f7fu : 0x7f80u);
    }
    return small_float::expand<7>(code, format);
  };
  return lane(input) | (lane(input >> stride) << 16);
}

}  // namespace emu::ptx
#endif
