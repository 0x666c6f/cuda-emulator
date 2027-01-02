// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_S2F6_DECODE_H
#define CUDA_EMULATOR_PTX_S2F6_DECODE_H

#include "arith.h"

namespace emu::ptx {

template <bool Relu>
inline uint32_t s2f6_decode(uint16_t source) {
  const auto lane = [](unsigned byte) -> uint32_t {
    const int signed_byte = int(byte) - ((byte & 128u) ? 256 : 0);
    if constexpr (Relu) {
      if (signed_byte < 0) return 0;
    }
    // Every signed byte times 2^-6 fits exactly in FP32 and BF16.
    return bits<uint32_t>(float(signed_byte) * 0x1p-6f) >> 16;
  };
  return lane(source & 255u) | (lane(source >> 8) << 16);
}

}  // namespace emu::ptx
#endif
