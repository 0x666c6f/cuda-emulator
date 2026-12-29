// SPDX-License-Identifier: Apache-2.0
// Operands of the two products, and D in whole numbers. The unit is 2^-6: a product of two factors is a number of quarters, and two scales make it 2^-4 to 2^4
// times as large. All operands are finite.
#pragma once
#include <math.h>

#include "scaled.h"

namespace scaled {
constexpr uint32_t kDecoy = 0x78;  // the scale in the bytes that the selectors do not name
struct Case {
  bool mxfp4;
  uint32_t selector, warp, side;
  bool large;  // C is 2^24, beside which FP32 has no odd numbers
};
inline uint32_t mix(const Case& t, uint32_t seed, uint32_t i, uint32_t k) { return seed * i + 11 * k + 5 * i * k + 3 * t.selector + 7 * t.warp + 13 * t.side; }
// In halves. E4M3 has all from -15 to 15, E2M1 these eight and their negatives.
inline int factor(const Case& t, uint32_t seed, uint32_t i, uint32_t k) {
  constexpr int e2m1[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  const uint32_t m = mix(t, seed, i, k);
  return !t.mxfp4 ? int(m % 31) - 15 : m % 16 < 8 ? e2m1[m % 8] : -e2m1[m % 8];
}
inline int a_of(const Case& t, uint32_t row, uint32_t k) { return factor(t, 17, row, k); }
inline int b_of(const Case& t, uint32_t column, uint32_t k) { return factor(t, 23, column + 16, k); }
// Half h of K has a scale of its own in MXFP4.
inline uint32_t scale_a(const Case& t, uint32_t row, uint32_t h) { return 125 + (row + 2 * h + t.selector) % 5; }
inline uint32_t scale_b(const Case& t, uint32_t column, uint32_t h) { return 125 + (3 * column + h + t.warp) % 5; }
inline int c_of(const Case& t, uint32_t row, uint32_t column) { return t.large ? 1 << 24 : int(8 * row + column) - 50; }

inline uint32_t code(const Case& t, int halves) {
  const uint32_t m = uint32_t(halves < 0 ? -halves : halves), sign = halves < 0;
  if (t.mxfp4) return sign << 3 | (m < 5 ? m : m == 6 ? 5 : m == 8 ? 6 : 7);
  if (!m) return 0;
  const uint32_t top = 31 - uint32_t(__builtin_clz(m));  // m / 2 = 1.xxx * 2^(top - 1)
  return sign << 7 | (top - 1 + 7) << 3 | ((m << 3 >> top) & 7);
}
// The operands of a lane, by the text of the headers.
inline Fragments fragments(const Case& t, uint32_t lane) {
  const uint32_t g = lane / 4, q = lane % 4;
  Fragments f = {};
  for (uint32_t r = 0; r < 4; ++r) {
    f.c[r] = float(c_of(t, g + 8 * (r / 2), 2 * q + r % 2));
    if (t.mxfp4)
      for (uint32_t j = 0; j < 8; ++j) f.a[r] |= code(t, a_of(t, g + 8 * (r % 2), 32 * (r / 2) + 8 * q + j)) << 4 * j;
    else
      for (uint32_t j = 0; j < 4; ++j) f.a[r] |= code(t, a_of(t, g + 8 * (r % 2), 16 * (r / 2) + 4 * q + j)) << 8 * j;
  }
  for (uint32_t r = 0; r < 2; ++r)
    if (t.mxfp4)
      for (uint32_t j = 0; j < 8; ++j) f.b[r] |= code(t, b_of(t, g, 32 * r + 8 * q + j)) << 4 * j;
    else
      for (uint32_t j = 0; j < 4; ++j) f.b[r] |= code(t, b_of(t, g, 16 * r + 4 * q + j)) << 8 * j;
  const Selector s = t.mxfp4 ? mxfp4_selector(t.selector) : e4m3_selector(t.selector);
  f.scale_a = f.scale_b = kDecoy * 0x01010101u;
  const auto put = [](uint32_t& word, uint32_t byte, uint32_t v) { word = (word & ~(255u << 8 * byte)) | v << 8 * byte; };
  for (uint32_t h = 0; h < (t.mxfp4 ? 2 : 1); ++h) {
    if (q / 2 == s.thread_a) put(f.scale_a, s.byte_a + h, scale_a(t, g + 8 * (q % 2), h));
    if (q == s.thread_b) put(f.scale_b, s.byte_b + h, scale_b(t, g, h));
  }
  return f;
}
// To 24 bits, to nearest, ties to even.
inline int64_t fp32(int64_t v) {
  const int64_t m = v < 0 ? -v : v;
  int by = 0;
  while (m >> by >= 1 << 24) ++by;
  int64_t kept = m >> by;
  const int64_t rest = m - (kept << by), half = by ? int64_t(1) << (by - 1) : 1;
  kept += rest > half || (rest == half && (kept & 1));
  return v < 0 ? -(kept << by) : kept << by;
}
// E4M3 is only taken with a small C, where every sum is exact. For MXFP4 rounding 0 is one rounding here, and rounding 1 has one behind each product.
inline float expected(const Case& t, uint32_t row, uint32_t column, int rounding) {
  int64_t d = 64 * int64_t(c_of(t, row, column));
  for (uint32_t k = 0; k < (t.mxfp4 ? 64 : 32); ++k) {
    const uint32_t h = t.mxfp4 ? k / 32 : 0;
    d += int64_t(a_of(t, row, k) * b_of(t, column, k)) * (1 << (scale_a(t, row, h) + scale_b(t, column, h) - 250));
    if (rounding == 1) d = fp32(d);
  }
  return ldexpf(float(fp32(d)), -6);
}
}  // namespace scaled
