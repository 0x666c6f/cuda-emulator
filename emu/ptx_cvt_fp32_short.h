// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_CVT_FP32_SHORT_H
#define CUDA_EMULATOR_PTX_CVT_FP32_SHORT_H

#include "rounding.h"

namespace emu::ptx {

template <int Fraction>
struct Fp32ShortTarget {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Fraction, E = 15 - M;
};

template <int Fraction, rounding::Mode Round, bool Flush>
inline uint16_t narrow_fp32_short(float x) {
  using Dest = Fp32ShortTarget<Fraction>;
  const auto n = rounding::number<rounding::F32>(x);
  if (n.kind == rounding::Number::nan) return 0x7fffu;
  if (n.kind == rounding::Number::infinite)
    return rounding::special<Dest>(n.negative, true);
  // GB10 flushes FP32 subnormals for the BF16 destination in this
  // instruction. FP16 directed rounding still sees those source bits.
  if constexpr (Flush && Fraction == 7) {
    if ((bits<uint32_t>(x) & 0x7fffffffu) < 0x00800000u)
      return rounding::special<Dest>(n.negative, false);
  }
  return rounding::rounded<Dest, Round>(n.negative, n.m, n.e);
}

}  // namespace emu::ptx
#endif
