// SPDX-License-Identifier: Apache-2.0
// add, sub and fma with FP16 or BF16 operands and an FP32 result (PTX ISA 8.6 mixed precision; FHADD and FHFMA on a GB10), outside API 1.
// The half operands widen without loss, then one FP32 operation rounds once: the rule of docs/PTX_MIXED_F32.md, checked against a GB10.
#ifndef CUDA_EMULATOR_PTX_MIXED_H
#define CUDA_EMULATOR_PTX_MIXED_H

#include <stdint.h>

namespace emu::ptx {

template <bool Bf16>
inline float widen_half(uint16_t h) {
  if constexpr (Bf16) {
    return bits<float>(uint32_t(h) << 16);
  } else {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u;
    uint32_t m = h & 0x3ffu;
    if (e == 31) return bits<float>(sign | 0x7f800000u | m << 13);
    if (e) return bits<float>(sign | (e + 112u) << 23 | m << 13);
    if (!m) return bits<float>(sign);
    int shift = 0;  // a subnormal half is a normal float
    while (!(m & 0x400u)) m <<= 1, ++shift;
    return bits<float>(sign | uint32_t(113 - shift) << 23 | (m & 0x3ffu) << 13);
  }
}

template <Arithmetic Op, rounding::Mode Mode, bool Saturate, bool Bf16>
inline float mixed(const char* conflict, uint16_t a, float c) {
  return arithmetic<Op, Mode, false, Saturate>(conflict, widen_half<Bf16>(a), c);
}

template <Arithmetic Op, rounding::Mode Mode, bool Saturate, bool Bf16>
inline float mixed(const char* conflict, uint16_t a, uint16_t b, float c) {
  return arithmetic<Op, Mode, false, Saturate>(conflict, widen_half<Bf16>(a), widen_half<Bf16>(b), c);
}

}  // namespace emu::ptx

#endif
