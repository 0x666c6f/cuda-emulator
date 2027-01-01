// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_FP46_HALF_H
#define CUDA_EMULATOR_PTX_FP46_HALF_H

#include "small_float.h"

namespace emu::ptx {

template <unsigned Exponent, unsigned Fraction, bool Relu>
inline uint32_t expand_fp46_to_half(uint16_t source) {
  constexpr small_float::Format format{Exponent, Fraction};
  constexpr unsigned bits = Exponent + Fraction + 1;
  constexpr unsigned mask = (1u << bits) - 1;
  constexpr unsigned sign = 1u << (bits - 1);
  constexpr unsigned stride = bits == 4 ? 4 : 8;

  const auto lane = [=](unsigned raw) -> uint32_t {
    const unsigned code = raw & mask;  // FP6 padding is outside the payload.
    if constexpr (Relu) {
      if (code & sign) return 0;
    }
    return small_float::expand<10>(code, format);
  };
  return lane(source) | (lane(source >> stride) << 16);
}

}  // namespace emu::ptx
#endif
