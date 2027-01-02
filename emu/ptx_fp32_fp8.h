// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_FP32_FP8_H
#define CUDA_EMULATOR_PTX_FP32_FP8_H

#include <stdint.h>
#include <string.h>
#include "e4m3x2.h"
#include "e5m2x2.h"

namespace emu::ptx {

template <bool E5M2, bool Relu>
inline uint16_t fp32_to_fp8_pair(float hi, float lo) {
  uint32_t high_bits, low_bits;
  memcpy(&high_bits, &hi, sizeof high_bits);
  memcpy(&low_bits, &lo, sizeof low_bits);
  const uint16_t packed = E5M2 ? cvt_rn_satfinite_e5m2x2_f32(high_bits, low_bits)
                               : cvt_rn_satfinite_e4m3x2_f32(high_bits, low_bits);
  if constexpr (!Relu) return packed;
  // The narrowing helpers map NaNs to positive canonical NaNs first.
  return ((packed & 0x8000u) ? 0u : (packed & 0xff00u)) |
         ((packed & 0x80u) ? 0u : (packed & 0xffu));
}

}  // namespace emu::ptx
#endif
