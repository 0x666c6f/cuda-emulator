// SPDX-License-Identifier: Apache-2.0
// GB10 .approx.ftz.f32 operations and a separate portable reference.
#ifndef CUDA_EMU_APPROX_FTZ_H
#define CUDA_EMU_APPROX_FTZ_H

#include "approx_unit.h"
#include "arith.h"
#include "fdiv_rn.h"

namespace emu {
// These forms flush subnormal inputs and outputs, irrespective of host FTZ.
inline float ex2_approx_ftz(float x) {
  return bits<float>(approx_unit::ex2(bits<uint32_t>(x)));
}

inline float rcp_approx_ftz(float x) {
  return bits<float>(approx_unit::rcp(bits<uint32_t>(x)));
}

inline float rsqrt_approx_ftz(float x) {
  return bits<float>(approx_unit::inverse_root(bits<uint32_t>(x)));
}

// Keep the original error-bounded arithmetic as a separate reference.
namespace portable_approx {
namespace approx_detail {
using Wide = unsigned __int128;
constexpr uint32_t sign = 0x80000000u;
constexpr uint32_t unit = 0x00800000u;
constexpr uint32_t inf = 0x7f800000u;

inline float flush(float x) {
  const uint32_t w = bits<uint32_t>(x);
  return (w & ~sign) < unit ? bits<float>(w & sign) : x;
}

// Input magnitude in [2^-26,128). Split it into the floor of the signed
// value and a fraction in [0,1). Its Q62 representation is exact here.
inline uint32_t exp_word(uint32_t w) {
  const uint32_t mag = w & ~sign;
  if (mag > inf) return kNan;
  if (w >= 0xc2fc0001u) return 0;      // below -126, including -inf
  if (!(w & sign) && mag >= 0x43000000u) return inf;  // +128 and above
  if (mag < 0x32800000u) return 0x3f800000u;
  const int e = int(mag >> 23) - 127;
  const Wide fixed = Wide(unit | (mag & (unit - 1))) << (e + 39);
  int whole = int(fixed >> 62);
  constexpr uint64_t one = uint64_t(1) << 62;
  uint64_t f = uint64_t(fixed) & (one - 1);
  if (w & sign) {
    whole = -whole - int(f != 0);
    if (f) f = one - f;
  }

  // Nearest integers to 2^62 * log(2)^i / i!, i = 0..15.
  constexpr uint64_t a[] = {
      0x4000000000000000, 0x2c5c85fdf473de6b, 0xf5fdeffc162c754, 0x38d611ae09417f1,
      0x9d955b7dd273b9, 0x15d87fe78a6731, 0x2861225f0d8f1, 0x3ff97f8b1162,
      0x58b0088e972, 0x6d494f4e58, 0x7933d4563, 0x7a32b1cd,
      0x70ef594, 0x605865, 0x4c526, 0x386e};
  uint64_t y = a[15];
  for (int i = 14; i >= 0; --i) y = a[i] + uint64_t((Wide(y) * f) >> 62);
  // Remove 39 fractional bits. A carry into the next exponent is valid.
  constexpr uint64_t half = uint64_t(1) << 38;
  const uint32_t m = uint32_t((y + half - 1 + ((y >> 39) & 1)) >> 39);
  return (uint32_t(whole + 126) << 23) + m;
}

inline uint32_t rsqrt_word(uint32_t w) {
  const uint32_t mag = w & ~sign;
  if (mag < unit) return (w & sign) | inf;
  if (w & sign || mag > inf) return kNan;
  if (mag == inf) return 0;

  // x = m * 2^(e-23) with e even. The exact significand of 1/sqrt(x)
  // in units of 2^(-24-e/2) is sqrt(2^71/m), between 2^23 and 2^24.
  int e = int(w >> 23) - 127;
  uint32_t m = unit | (w & (unit - 1));
  if (e % 2) { m <<= 1; --e; }
  constexpr Wide target = Wide(1) << 71;
  uint32_t r = unit;
  for (uint32_t bit = unit >> 1; bit; bit >>= 1) {
    const uint32_t trial = r | bit;
    if (Wide(trial) * trial * m <= target) r = trial;
  }
  // The midpoint cannot be exact: (2r+1)^2 * m has an odd factor > 1.
  const uint32_t twice = 2*r + 1;
  if (Wide(twice) * twice * m < 4*target) ++r;
  return (uint32_t(125 - e / 2) << 23) + r;
}
}  // namespace approx_detail

inline float ex2_approx_ftz(float x) {
  return bits<float>(approx_detail::exp_word(bits<uint32_t>(x)));
}

inline float rcp_approx_ftz(float x) {
  return approx_detail::flush(div_rn(1.0f, approx_detail::flush(x)));
}

inline float rsqrt_approx_ftz(float x) {
  return bits<float>(approx_detail::rsqrt_word(bits<uint32_t>(x)));
}
}  // namespace portable_approx
}  // namespace emu
#endif
