/* tensor_sum.h: how a tensor core of a GB10 (sm_121a) adds up one element of D = C + Σ a·b with an FP32 C and D.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * PTX leaves the order and the rounding open. This is what captures from a GB10 have, word for word
 * (tests/mma_gb10/README.md). An addend is C or one product; its exponent is the exponent field of C without its bias, or
 * the sum of the two factors' and of their scales'. A product is not normalized first: 1.5 · 1.5 has exponent 0, not 1.
 *
 *   1. top = the largest exponent of all addends that are not zero.
 *   2. The magnitude of every addend is cut off, not rounded, below 2^(top − 25).
 *   3. What is left is added exactly, all products of the instruction and C at once: no order, no rounding in between.
 *   4. The sum is cut off to the 24 bits of an FP32, toward zero.
 *
 * For BF16 K=16 and scaled E4M3 K=32 the alignment unit in step 2 is at least 2^-158. If step 4 leaves
 * zero magnitude the result is +0. A nonzero subnormal C contributes exponent -126 in step 1. */
#ifndef CUDA_EMU_TENSOR_SUM_H
#define CUDA_EMU_TENSOR_SUM_H

#include <stdint.h>

#include "arith.h"

namespace emu {
namespace tensor {

constexpr int kFraction = 25; /* bits an addend keeps below 2^top */

/* A factor: value = mantissa · 2^(exponent − M), or no number at all. */
struct Factor {
  int32_t mantissa, exponent;
  enum Kind : uint8_t { finite, infinite, nan } kind;
};

/* A sign, E bits of exponent and M of mantissa, as FP16, BF16 and FP32 have them. */
template <int E, int M>
inline Factor factor(uint32_t bits) {
  const uint32_t field = bits >> M & ((1u << E) - 1u), low = bits & ((1u << M) - 1u);
  const int32_t m = (int32_t)(low | (field ? 1u << M : 0u));
  const Factor::Kind kind = field != (1u << E) - 1u ? Factor::finite : low ? Factor::nan : Factor::infinite;
  return {bits >> (E + M) & 1u ? -m : m, (int32_t)(field ? field : 1u) - ((1 << (E - 1)) - 1), kind};
}

/* E4M3: the last code of each sign is a NaN, and there is no infinity. */
inline Factor factor_e4m3(uint32_t code) {
  const uint32_t field = code >> 3 & 15u, low = code & 7u;
  const int32_t m = (int32_t)(low | (field ? 8u : 0u));
  return {code & 128u ? -m : m, (int32_t)(field ? field : 1u) - 7, (code & 127u) == 127u ? Factor::nan : Factor::finite};
}

/* The magnitude of an addend with F bits of fraction in units of 2^(top − 25). */
template <int F>
inline int64_t aligned(int32_t mantissa, int32_t exponent, int32_t top) {
  static_assert(F <= kFraction, "an addend with more fraction than the grid");
  const int32_t below = top - exponent;
  const uint32_t m = (uint32_t)(mantissa < 0 ? -mantissa : mantissa) << (kFraction - F), kept = below < 32 ? m >> below : 0u;
  return mantissa < 0 ? -(int64_t)kept : (int64_t)kept;
}

/* sum · 2^(top − 25), cut off to FP32. */
inline float cut(int64_t sum, int32_t top) {
  if (sum == 0) return 0.0f;
  const uint32_t sign = sum < 0 ? 0x80000000u : 0u;
  const uint64_t m = (uint64_t)(sum < 0 ? -sum : sum);
  const int32_t grid = top - kFraction, normal = grid + (64 - __builtin_clzll(m)) - 24; /* the last place of 24 bits */
  const int32_t last = normal < -149 ? -149 : normal, by = last - grid;
  if (last + 150 >= 255) return bits<float>(sign | 0x7F800000u);
  const uint32_t kept = by >= 64 ? 0u : by >= 0 ? (uint32_t)(m >> by) : (uint32_t)(m << -by);
  return bits<float>(sign | (((uint32_t)(last + 149) << 23) + kept)); /* the leading bit of a normal value carries into the exponent */
}

/* C + Σ a[k] · b[k] · 2^scale of N finite products of factors with M bits of fraction. */
template <int M, int N>
inline float add(float c, const Factor* a, const Factor* b, int32_t scale) {
  const Factor from = factor<8, 23>(bits<uint32_t>(c));
  int32_t product[N], exponent[N], top = INT32_MIN;
  for (int k = 0; k < N; k++) {
    product[k] = a[k].mantissa * b[k].mantissa;
    exponent[k] = a[k].exponent + b[k].exponent + scale;
    const int32_t e = product[k] ? exponent[k] : INT32_MIN;
    top = e > top ? e : top;
  }
  if (from.mantissa && from.exponent > top) top = from.exponent;
  if (top == INT32_MIN) return 0.0f;
  // Only these two shapes use this measured underflow rule. MXFP4 calls cut directly with its own grid.
  constexpr bool measured = (M == 7 && N == 16) || (M == 3 && N == 32);
  constexpr int min_top = -158 + kFraction;
  if (measured && top < min_top) top = min_top;
  int64_t sum = from.mantissa ? aligned<23>(from.mantissa, from.exponent, top) : 0;
  for (int k = 0; k < N; k++) sum += product[k] ? aligned<2 * M>(product[k], exponent[k], top) : 0;
  const float d = cut(sum, top);
  return measured && bits<uint32_t>(d) == 0x80000000u ? 0.0f : d;
}

/* The same with any operands: IEEE-754's answer where one of them is no number. */
template <int M, int N>
inline float add_any(float c, const Factor* a, const Factor* b, int32_t scale) {
  const uint32_t from = bits<uint32_t>(c);
  bool nan = (from & 0x7FFFFFFFu) > 0x7F800000u, inf[2] = {from == 0x7F800000u, from == 0xFF800000u};
  for (int k = 0; k < N; k++) {
    if (a[k].kind == Factor::finite && b[k].kind == Factor::finite) continue;
    nan |= a[k].kind == Factor::nan || b[k].kind == Factor::nan || a[k].mantissa == 0 || b[k].mantissa == 0;
    inf[(a[k].mantissa < 0) != (b[k].mantissa < 0)] = true;
  }
  if (nan || (inf[0] && inf[1])) return bits<float>(kNan);
  if (inf[0] || inf[1]) return bits<float>(inf[0] ? 0x7F800000u : 0xFF800000u);
  return add<M, N>(c, a, b, scale);
}

}  // namespace tensor
}  // namespace emu

#endif
