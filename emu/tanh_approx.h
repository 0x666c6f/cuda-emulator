// SPDX-License-Identifier: Apache-2.0
// `tanh.approx.f16` and `tanh.approx.bf16` on words, with the bits of a GB10 for all 65,536 words of each type. half.h and include/cuda_bf16.h have
// htanh_approx and h2tanh_approx from them: on a GB10 each half of a pair is as the number alone. Outside API 1.
//
// The GB10 does not round to nearest here, as its htanh does. It cuts the inner value off toward zero:
//   below 2^-8 or so (kLow) the input comes back, from 8 (FP16) on 1 with the sign; between them tanh is cut off to the type.
// The inner value is no exact tanh, so 24 numbers of FP16 and 1 of BF16 end one place beside that cut, where tanh is next to a number of the type. They are listed.
// Measured, not from a document: another GPU may give other bits.
#ifndef CUDA_EMULATOR_TANH_APPROX_H
#define CUDA_EMULATOR_TANH_APPROX_H

#include <math.h>
#include <stdint.h>

namespace emu {
namespace tanh_detail {

// M bits of fraction, E = 15 - M of exponent. `up` and `down` end with 0.
template <int M>
inline uint16_t cut(uint16_t w, uint16_t low, uint16_t high, const uint16_t* up, const uint16_t* down) {
  constexpr int bias = (1 << (14 - M)) - 1;
  const uint16_t sign = w & 0x8000u, a = w & 0x7FFFu;
  if (a > ((1 << (15 - M)) - 1) << M) return 0x7FFFu;
  if (a < low) return w;
  if (a >= high) return uint16_t(sign | bias << M);
  const double y = ::tanh(ldexp(double((a & ((1 << M) - 1)) | 1 << M), (a >> M) - bias - M));  // never within 2^-28 of the next number, and exact to 2^-50
  const int e = ilogb(y);
  int code = ((e + bias - 1) << M) + int(ldexp(y, M - e));
  for (; *up; ++up) code += *up == a;
  for (; *down; ++down) code -= *down == a;
  return uint16_t(sign | code);
}

}  // namespace tanh_detail

inline uint16_t tanh_approx_f16(uint16_t w) {
  static const uint16_t up[] = {0x29C6, 0x2C95, 0x2C96, 0x2E39, 0x2E9D, 0x3064, 0x323F, 0x32FF, 0x355B, 0x372D, 0x3824, 0x399A, 0x3CC9, 0x3DE3, 0x3ED6, 0x4080, 0};
  static const uint16_t down[] = {0x2D3F, 0x39F8, 0x3C8E, 0x3C9D, 0x3DB8, 0x3E23, 0x3EAB, 0x4429, 0};
  return tanh_detail::cut<10>(w, 0x1C08, 0x4800, up, down);
}
inline uint16_t tanh_approx_bf16(uint16_t w) {
  static const uint16_t up[] = {0}, down[] = {0x3F3F, 0};
  return tanh_detail::cut<7>(w, 0x3B81, 0x4100, up, down);
}

}  // namespace emu

#endif
