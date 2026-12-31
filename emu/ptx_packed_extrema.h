// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_PACKED_EXTREMA_H
#define CUDA_EMULATOR_PTX_PACKED_EXTREMA_H

#include <stdint.h>

namespace emu::ptx {

template <unsigned Width, bool Signed, bool Max, bool Relu>
inline uint32_t packed_extrema(uint32_t a, uint32_t b) {
  constexpr uint32_t mask = (1u << Width) - 1;
  constexpr uint32_t bias = Signed ? 1u << (Width - 1) : 0u;
  uint32_t result = 0;
  for (unsigned shift = 0; shift < 32; shift += Width) {
    const uint32_t x = (a >> shift) & mask;
    const uint32_t y = (b >> shift) & mask;
    const bool less = (x ^ bias) < (y ^ bias);
    const uint32_t selected = less == Max ? y : x;
    result |= (Relu && (selected & bias) ? 0u : selected) << shift;
  }
  return result;
}

}  // namespace emu::ptx

#endif
