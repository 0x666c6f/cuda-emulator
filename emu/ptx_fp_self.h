// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_FP_SELF_H
#define CUDA_EMULATOR_PTX_FP_SELF_H

#include <stdint.h>
#include <string.h>

namespace emu::ptx {

template<class T, class U, unsigned Fraction, bool Flush, bool Saturate>
inline T fp_self_convert(T input) {
  static_assert(sizeof(T) == sizeof(U));
  constexpr U sign_mask = U(1) << (sizeof(U) * 8 - 1);
  constexpr U fraction_unit = U(1) << Fraction;
  constexpr U infinity = sign_mask - fraction_unit;
  constexpr U one = (infinity >> 1) & ~(fraction_unit - 1);
  U raw;
  memcpy(&raw, &input, sizeof raw);
  const U magnitude = raw & (sign_mask - 1);
  if constexpr (Saturate) {
    if ((raw & sign_mask) || magnitude > infinity) raw = 0;
    else if (magnitude > one) raw = one;
    else if constexpr (Flush) {
      if (magnitude < fraction_unit) raw = 0;
    }
  } else {
    if (magnitude > infinity) raw = sign_mask - 1;
    else if constexpr (Flush) {
      if (magnitude < fraction_unit) raw &= sign_mask;
    }
  }
  T result;
  memcpy(&result, &raw, sizeof result);
  return result;
}

}  // namespace emu::ptx
#endif
