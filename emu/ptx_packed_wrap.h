// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_PACKED_WRAP_H
#define CUDA_EMULATOR_PTX_PACKED_WRAP_H

#include <stdint.h>

namespace emu::ptx {

template <unsigned Width, bool Subtract>
inline uint32_t packed_wrap(uint32_t a, uint32_t b) {
  constexpr uint32_t mask = (1u << Width) - 1;
  uint32_t result = 0;
  for (unsigned shift = 0; shift < 32; shift += Width) {
    const uint32_t x = (a >> shift) & mask;
    const uint32_t y = (b >> shift) & mask;
    const uint32_t value = Subtract ? x - y : x + y;
    result |= (value & mask) << shift;
  }
  return result;
}

inline uint32_t packed_negate_s8(uint32_t a) {
  return packed_wrap<8, true>(0u, a);
}

}  // namespace emu::ptx

#endif
