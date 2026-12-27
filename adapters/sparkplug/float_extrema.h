// SPDX-License-Identifier: Apache-2.0
// Opt in where the device source is included. Do not replace host or std math.
#pragma once
#include "../../emu/arith.h"
#include <limits>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "float_extrema requires NaNs and signed zeros"
#endif
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && FLT_MANT_DIG == 24,
              "float_extrema requires IEEE binary32");

namespace emu::extrema {

// CUDA ignores one NaN, including a signaling encoding. Never feed an sNaN
// to the host comparison. For two NaNs use the emulator's quiet NaN policy.
inline float select(float x, float y, bool maximum) {
  const uint32_t a = bits<uint32_t>(x), b = bits<uint32_t>(y);
  const bool nan_a = (a & 0x7fffffffu) > 0x7f800000u;
  const bool nan_b = (b & 0x7fffffffu) > 0x7f800000u;
  if (nan_a) return nan_b ? bits<float>(kNan) : y;
  if (nan_b) return x;

  // Increasing binary32 order, including subnormals and -0 < +0.
  auto key = [](uint32_t u) { return u >> 31 ? ~u : u ^ 0x80000000u; };
  const bool take_x = maximum ? key(a) > key(b) : key(a) < key(b);
  return take_x ? x : y;
}

inline float fmaxf(float x, float y) { return select(x, y, true); }
inline float fminf(float x, float y) { return select(x, y, false); }

}  // namespace emu::extrema
