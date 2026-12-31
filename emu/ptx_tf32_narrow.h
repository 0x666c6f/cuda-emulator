// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMULATOR_PTX_TF32_NARROW_H
#define CUDA_EMULATOR_PTX_TF32_NARROW_H

#include <stdint.h>
#include <string.h>

namespace emu::ptx {

enum class Tf32Round { even, away, zero };

template <Tf32Round Mode, bool Saturate, bool Relu>
inline uint32_t tf32_narrow(float input) {
  uint32_t word;
  memcpy(&word, &input, sizeof word);
  constexpr uint32_t sign_mask = 0x80000000u;
  constexpr uint32_t infinity = 0x7f800000u;
  constexpr uint32_t quantum = 0x2000u;
  constexpr uint32_t fraction_mask = quantum - 1;
  const uint32_t sign = word & sign_mask;
  uint32_t magnitude = word & ~sign_mask;
  if (magnitude > infinity) {
    // CUDA 13.5 ptxas on GB10 emits different NaN paths for RNA and RN/RZ.
    if constexpr (Mode == Tf32Round::away) {
      const uint32_t payload = magnitude & ~fraction_mask;
      return sign | (Saturate ? payload - quantum : payload);
    }
    return 0x7fffe000u;
  }
  if constexpr (Relu) {
    if (sign) return 0;
  }
  if constexpr (Mode == Tf32Round::away)
    magnitude += quantum / 2;
  if constexpr (Mode == Tf32Round::even)
    magnitude += quantum / 2 - 1 + ((magnitude / quantum) & 1u);
  magnitude &= ~fraction_mask;
  if constexpr (Saturate) {
    if (magnitude == infinity) magnitude -= quantum;
  }
  return sign | magnitude;
}

}  // namespace emu::ptx
#endif
