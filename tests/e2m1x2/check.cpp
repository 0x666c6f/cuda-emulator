// SPDX-License-Identifier: Apache-2.0
#include "e2m1x2.h"

#include <stdio.h>
#include <stdlib.h>

namespace {
using emu::cvt_rn_f16x2_e2m1x2;
using emu::cvt_rn_satfinite_e2m1x2_f16x2;

static_assert(cvt_rn_f16x2_e2m1x2(0xf1) == 0xc6003800u);
static_assert(cvt_rn_f16x2_e2m1x2(0x08) == 0x00008000u);
static_assert(cvt_rn_satfinite_e2m1x2_f16x2(0xfc00ff81u) == 0xf7);
static_assert(cvt_rn_satfinite_e2m1x2_f16x2(0xb4003a00u) == 0x82);
static_assert(cvt_rn_satfinite_e2m1x2_f16x2(0x45014500u) == 0x76);

void equal(const char* test, unsigned input, unsigned actual, unsigned expected) {
  if (actual == expected) return;
  fprintf(stderr, "%s input=%08x got=%08x expected=%08x\n", test, input, actual, expected);
  exit(1);
}

// Literal binary16 encodings in nibble order, including both zeros.
constexpr uint32_t bits[] = {
    0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600,
    0x8000, 0xb800, 0xbc00, 0xbe00, 0xc000, 0xc200, 0xc400, 0xc600};

enum class Rule { even, toward_zero_ties, away_ties, overflow_zero, signed_nan, positive_zero };

// Compare exact distances in units of 2^-24, the least positive binary16.
// The largest finite magnitude here is 65504 * 2^24, below 2^40.
unsigned reference(unsigned h, Rule rule = Rule::even) {
  const unsigned sign = h >> 15 ? 8 : 0;
  const unsigned exp = (h >> 10) & 31, fraction = h & 1023;
  if (exp == 31) {
    if (fraction) return rule == Rule::signed_nan ? sign + 7 : 7;
    return rule == Rule::overflow_zero ? sign : sign + 7;
  }
  const uint64_t value = exp ? uint64_t(1024 + fraction) << (exp - 1) : fraction;
  if (rule == Rule::overflow_zero && value > (uint64_t(6) << 24)) return sign;
  constexpr unsigned twice[] = {0, 1, 2, 3, 4, 6, 8, 12};
  unsigned best = 0;
  uint64_t distance = value;
  for (unsigned k = 1; k < 8; ++k) {
    const uint64_t point = uint64_t(twice[k]) << 23;
    const uint64_t diff = point > value ? point - value : value - point;
    const bool win_tie = rule == Rule::away_ties || (rule != Rule::toward_zero_ties && k % 2 == 0);
    if (diff < distance || (diff == distance && win_tie)) {
      best = k;
      distance = diff;
    }
  }
  return rule == Rule::positive_zero && best == 0 ? 0 : sign + best;
}

void midpoint_anchors() {
  // 1/4, 3/4, 5/4, 7/4, 5/2, 7/2, 5. Offsets follow magnitude, also for negatives.
  constexpr unsigned mid[] = {0x3400, 0x3a00, 0x3d00, 0x3f00, 0x4100, 0x4300, 0x4500};
  constexpr unsigned tied[] = {0, 2, 2, 4, 4, 6, 6};
  for (unsigned s = 0; s < 2; ++s) {
    for (unsigned k = 0; k < 7; ++k) {
      const unsigned h = mid[k] + s * 32768;
      equal("before tie", h - 1, reference(h - 1), 8 * s + k);
      equal("tie", h, reference(h), 8 * s + tied[k]);
      equal("after tie", h + 1, reference(h + 1), 8 * s + k + 1);
    }
  }
}

void bytes() {
  unsigned swaps = 0, hidden = 0;
  for (unsigned b = 0; b < 256; ++b) {
    const unsigned lo = b % 16, hi = b / 16;
    const uint32_t expected = bits[lo] + 65536u * bits[hi];
    const uint32_t got = cvt_rn_f16x2_e2m1x2(uint8_t(b));
    equal("expand", b, got, expected);
    equal("round trip", b, cvt_rn_satfinite_e2m1x2_f16x2(got), b);

    // Reversing both directions defeats a round trip, but fails the independent check.
    const uint32_t reversed = bits[hi] + 65536u * bits[lo];
    swaps += reversed != expected;
    hidden += 16 * reference(reversed % 65536) + reference(reversed / 65536) == b;
  }
  equal("reversed expansions", 0, swaps, 240);
  equal("paired reversals returning input", 0, hidden, 256);
}

void halves() {
  constexpr Rule wrong[] = {Rule::toward_zero_ties, Rule::away_ties, Rule::overflow_zero,
                            Rule::signed_nan, Rule::positive_zero};
  constexpr unsigned differences[] = {6, 8, 27648, 1023, 13313};
  constexpr unsigned population[] = {13313, 1535, 769, 511, 513, 511, 513, 16126,
                                    13313, 1535, 769, 511, 513, 511, 513, 14080};
  unsigned histogram[16] = {}, changed[5] = {}, comparisons = 0, swaps = 0;
  for (unsigned h = 0; h < 65536; ++h) {
    const unsigned code = reference(h);
    ++histogram[code];
    for (unsigned r = 0; r < 5; ++r) changed[r] += reference(h, wrong[r]) != code;

    // Fixed -0, +3, -infinity, signaling NaN and a sign-flipped copy.
    const unsigned neighbors[] = {0x8000u, 0x4200u, 0xfc00u, 0x7d55u, h ^ 0x8000u};
    for (unsigned other : neighbors) {
      const unsigned adjacent = reference(other);
      const uint32_t input[] = {h + 65536u * other, other + 65536u * h};
      const unsigned want[] = {code + 16 * adjacent, adjacent + 16 * code};
      for (unsigned pos = 0; pos < 2; ++pos) {
        const unsigned out = cvt_rn_satfinite_e2m1x2_f16x2(input[pos]);
        equal("pack", input[pos], out, want[pos]);
        swaps += out != want[1 - pos];
        ++comparisons;
      }
    }
  }
  for (unsigned k = 0; k < 16; ++k) equal("code population", k, histogram[k], population[k]);
  for (unsigned r = 0; r < 5; ++r) equal("wrong rule differences", r, changed[r], differences[r]);
  equal("packed comparisons", 0, comparisons, 655360);
  equal("reversed packed results", 0, swaps, 563208);
}
}  // namespace

int main() {
  midpoint_anchors();
  bytes();
  halves();
  puts("E2M1x2: 256 expansions and round trips, 655360 packed comparisons, controls passed");
}
