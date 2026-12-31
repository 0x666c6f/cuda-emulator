// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_BF16_FP8_H
#define CUDA_EMULATOR_PTX_BF16_FP8_H

#include "e4m3x2.h"
#include "e5m2x2.h"

namespace emu::ptx {

template <bool E5M2, bool Relu>
inline uint16_t bf16_to_fp8_pair(uint32_t source) {
  // Left-align each BF16 encoding, preserving all exponent and payload bits.
  const uint32_t high = source & 0xffff0000u, low = source << 16;
  const uint16_t packed = E5M2 ? cvt_rn_satfinite_e5m2x2_f32(high, low)
                               : cvt_rn_satfinite_e4m3x2_f32(high, low);
  if constexpr (!Relu) return packed;
  return ((packed & 0x8000u) ? 0u : (packed & 0xff00u)) |
         ((packed & 0x80u) ? 0u : (packed & 0xffu));
}

}  // namespace emu::ptx
#endif
