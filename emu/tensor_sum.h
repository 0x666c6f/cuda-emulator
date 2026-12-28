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
 * Not measured, and kept as this emulator had it: a NaN or an infinity among the operands goes the way of IEEE-754, a sum
 * past FP32 is an infinity, and one below 2^-126 is a subnormal. That an exact zero is always +0, that a zero has no part in
 * step 1, and that a subnormal factor has the exponent of the least normal one, are assumptions too. */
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

/* The magnitude of an addend with F bits of fraction in units of 2^(top − kFrac). */
template <int F, int kFrac = kFraction>
inline int64_t aligned(int32_t mantissa, int32_t exponent, int32_t top) {
  const int32_t sh = kFrac - F - (top - exponent);
  const uint32_t mag = (uint32_t)(mantissa < 0 ? -mantissa : mantissa);
  const uint32_t kept = sh >= 0 ? (sh < 32 ? (mag << sh) : 0u) : ((-sh) < 32 ? (mag >> (-sh)) : 0u);
  return mantissa < 0 ? -(int64_t)kept : (int64_t)kept;
}

/* sum · 2^(top − kFrac), cut off to FP32 and (when kOutBits < 24) truncated toward zero to kOutBits significand bits. */
template <int kFrac = kFraction, int kOutBits = 24>
inline float cut(int64_t sum, int32_t top) {
  static_assert(kOutBits >= 1 && kOutBits <= 24, "FP32 output precision must be in [1, 24]");
  if (sum == 0) return 0.0f;
  const uint32_t sign = sum < 0 ? 0x80000000u : 0u;
  const uint64_t m = (uint64_t)(sum < 0 ? -sum : sum);
  const int32_t grid = top - kFrac, normal = grid + (64 - __builtin_clzll(m)) - 24; /* the last place of 24 bits */
  const int32_t last = normal < -149 ? -149 : normal, by = last - grid;
  if (last + 150 >= 255) return bits<float>(sign | 0x7F800000u);
  const uint32_t kept = by >= 64 ? 0u : by >= 0 ? (uint32_t)(m >> by) : (uint32_t)(m << -by);
  uint32_t out = sign | (((uint32_t)(last + 149) << 23) + kept); /* the leading bit of a normal value carries into the exponent */
  if constexpr (kOutBits < 24) {
    if ((out & 0x7F800000u) != 0u) out &= ~((1u << (24 - kOutBits)) - 1u);
  }
  return bits<float>(out);
}

/* C + Σ a[k] · b[k] · 2^scale of N finite products of factors with M bits of fraction. */
template <int M, int N, int kFrac = kFraction, int kOutBits = 24>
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
  int64_t sum = from.mantissa ? aligned<23, kFrac>(from.mantissa, from.exponent, top) : 0;
  for (int k = 0; k < N; k++) sum += product[k] ? aligned<2 * M, kFrac>(product[k], exponent[k], top) : 0;
  return cut<kFrac, kOutBits>(sum, top);
}

/* The same with any operands: IEEE-754's answer where one of them is no number. */
template <int M, int N, int kFrac = kFraction, int kOutBits = 24>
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
  return add<M, N, kFrac, kOutBits>(c, a, b, scale);
}

}  // namespace tensor
}  // namespace emu

#endif
