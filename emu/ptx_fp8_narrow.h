// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_FP8_NARROW_H
#define CUDA_EMULATOR_PTX_FP8_NARROW_H

#include "e4m3x2.h"
#include "e5m2x2.h"

namespace emu::ptx {

template <bool E5M2>
constexpr uint16_t fp8_pair_narrow_relu(uint32_t input) {
  // Narrowing already maps either sign of NaN to positive canonical NaN.
  // Inspect each result byte independently so the other lane is preserved.
  const uint16_t code = E5M2 ? cvt_rn_satfinite_e5m2x2_f16x2(input)
                             : cvt_rn_satfinite_e4m3x2_f16x2(input);
  const uint16_t high = (code & 0x8000u) ? 0u : (code & 0xff00u);
  const uint16_t low = (code & 0x80u) ? 0u : (code & 0xffu);
  return high | low;
}

}  // namespace emu::ptx
#endif
