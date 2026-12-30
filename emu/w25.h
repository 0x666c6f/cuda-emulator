// SPDX-License-Identifier: Apache-2.0
// One 64-column W25 group of a 16 by 8 tile. Opt-in, outside API 1.
#ifndef CUDA_EMU_W25_H
#define CUDA_EMU_W25_H

#include "cuda_emu.h"

namespace emu {
namespace w25 {

enum class Rounding { fused, separate };

// The two codes of a column pair occupy the same bit positions in adjacent bytes.
inline uint32_t pair(uint32_t word) {
  constexpr uint32_t book[] = {0xbe0b, 0xb73f, 0x373f, 0x3e0b};
  return book[word & 3] | (book[(word >> 8) & 3] << 16);
}

// Each lane supplies four code words for each of its two rows, the FP16 scales
// of those rows and four FP16 B fragments. Each call updates four FP32 sums.
// All 32 lanes participate, including lanes with zero B for a missing route.
template <Rounding mode>
inline void group(float (&total)[4], const uint32_t (&codes)[2][4], const uint16_t (&scales)[2],
                  const uint32_t (&activation)[4][2]) {
  static_assert(mode == Rounding::fused || mode == Rounding::separate, "unknown W25 rounding");
  running_lane();
  const uint32_t shift = 2 * (lane_number() & 3);
  float c[4] = {};
  for (int k = 0; k < 4; ++k) {
    const uint32_t lo = codes[0][k] >> shift, hi = codes[1][k] >> shift;
    const uint32_t a[4] = {pair(lo), pair(hi), pair(lo >> 16), pair(hi >> 16)};
    mma_fp16(c, a, activation[k]);
  }
  for (int j = 0; j < 4; ++j) {
    const float s = float_of_half(scales[j / 2]);
    if constexpr (mode == Rounding::fused)
      total[j] = fma_rn(s, c[j], total[j]);
    else
      total[j] = add_rn(total[j], mul_rn(s, c[j]));
  }
}

}  // namespace w25
}  // namespace emu

#endif
