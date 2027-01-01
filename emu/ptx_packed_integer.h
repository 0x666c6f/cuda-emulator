// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_PACKED_INTEGER_H
#define CUDA_EMULATOR_PTX_PACKED_INTEGER_H

#include <stdint.h>

namespace emu::ptx {

// These packed integer instructions clamp independently in each lane.
template <unsigned Width, bool Signed, bool Subtract>
inline uint32_t packed_integer_saturate(uint32_t a, uint32_t b) {
  constexpr uint32_t mask = (1u << Width) - 1;
  constexpr int32_t min_value = Signed ? -(1 << (Width - 1)) : 0;
  constexpr int32_t max_value = min_value + int32_t(mask);
  uint32_t result = 0;
  for (unsigned shift = 0; shift < 32; shift += Width) {
    const auto x = int32_t(((a >> shift) & mask) ^ uint32_t(-min_value)) + min_value;
    const auto y = int32_t(((b >> shift) & mask) ^ uint32_t(-min_value)) + min_value;
    const int32_t value = Subtract ? x - y : x + y;
    const int32_t clipped = value < min_value ? min_value : (value > max_value ? max_value : value);
    result |= (uint32_t(clipped) & mask) << shift;
  }
  return result;
}

}  // namespace emu::ptx

#endif
