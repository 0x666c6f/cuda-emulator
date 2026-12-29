// SPDX-License-Identifier: Apache-2.0
#include "e2m1x2.h"

#include <stdio.h>
#include <stdlib.h>

namespace {
using emu::cvt_rn_satfinite_e2m1x2_f32;
using emu::cvt_rn_satfinite_e2m1x2_f16x2;

static_assert(cvt_rn_satfinite_e2m1x2_f32(0x3e800001, 0xbf3fffff) == 0x19);
static_assert(cvt_rn_satfinite_e2m1x2_f32(0x40a00001, 0xc05fffff) == 0x7d);
static_assert(cvt_rn_satfinite_e2m1x2_f32(0x80000000, 0) == 0x80);
static_assert(cvt_rn_satfinite_e2m1x2_f32(0xff800001, 0xff800000) == 0x7f);

void equal(const char* label, uint32_t a, uint32_t b, unsigned got, unsigned want) {
  if (got == want) return;
  fprintf(stderr, "%s a=%08x b=%08x got=%x want=%x\n", label, unsigned(a), unsigned(b), got, want);
  exit(1);
}

enum Rule { even, ties_in, ties_out, lose_overflow, cap_four, signed_nan, unsigned_zero, rules };

// Independent of conversion thresholds: minimize exact distances in units of
// 2^-26 for 1/8 <= |x| < 8. Outside, only an endpoint can win.
unsigned oracle(uint32_t x, Rule rule) {
  const unsigned sign = x >> 31 ? 8 : 0;
  const unsigned e = (x >> 23) & 255, f = x & 0x7fffff;
  if (e == 255 && f) return rule == signed_nan ? sign + 7 : 7;
  if (e < 124) return rule == unsigned_zero ? 0 : sign;
  if (e >= 130) return sign + (rule == lose_overflow ? 0 : rule == cap_four ? 6 : 7);
  const uint32_t units = (0x800000u + f) << (e - 124);
  if (rule == lose_overflow && units > (6u << 26)) return sign;
  if (rule == cap_four && units > (4u << 26)) return sign + 6;
  constexpr unsigned twice[] = {0, 1, 2, 3, 4, 6, 8, 12};
  unsigned best = 0, distance = units;
  for (unsigned i = 1; i < 8; ++i) {
    const unsigned point = twice[i] << 25;
    const unsigned delta = point < units ? units - point : point - units;
    if (delta < distance || (delta == distance && (rule == ties_out || (rule != ties_in && i % 2 == 0)))) {
      best = i;
      distance = delta;
    }
  }
  return rule == unsigned_zero && !best ? 0 : sign + best;
}

// Wrong route only. Round the raw binary32 to binary16 RN, then call the old
// packed entry. The independent expected byte never uses this path.
constexpr uint32_t half_rn(uint32_t x) {
  const unsigned sign = (x >> 16) & 0x8000, e = (x >> 23) & 255, f = x & 0x7fffff;
  if (e == 255 && f) return 0x7e00;  // any half NaN narrows to +6
  if (e > 142) return sign + 0x7c00;
  if (e < 102) return sign;
  const unsigned shift = e < 113 ? 126 - e : 13;
  const unsigned sig = 0x800000 + f, kept = sig >> shift;
  const unsigned rem = sig - (kept << shift), halfway = 1u << (shift - 1);
  const unsigned base = e < 113 ? 0 : (e - 113) * 1024;
  return sign + base + kept + (rem > halfway || (rem == halfway && (kept & 1)));
}

static_assert(half_rn(0x3e800001) == 0x3400 && half_rn(0xbf3fffff) == 0xba00);
static_assert(cvt_rn_satfinite_e2m1x2_f16x2(0x3400ba00) == 0x0a);

struct Sample {
  uint32_t word, half;
  unsigned code[rules];
  explicit Sample(uint32_t x = 0) : word(x), half(half_rn(x)) {
    for (unsigned r = 0; r < rules; ++r) code[r] = oracle(x, Rule(r));
  }
};

struct Counts {
  unsigned total = 0, swapped = 0, via = 0, changed[rules]{};
  void check(const Sample& a, const Sample& b) {
    const unsigned want = 16 * a.code[even] + b.code[even];
    const unsigned got = cvt_rn_satfinite_e2m1x2_f32(a.word, b.word);
    equal("packed", a.word, b.word, got, want);
    ++total;
    swapped += (16 * b.code[even] + a.code[even] != want);
    via += (cvt_rn_satfinite_e2m1x2_f16x2((a.half << 16) | b.half) != want);
    for (unsigned r = 1; r < rules; ++r)
      changed[r] += (16 * a.code[r] + b.code[r] != want);
  }

  void verify(unsigned n, unsigned swap, unsigned half, unsigned in, unsigned out,
              unsigned lost, unsigned cap, unsigned nan, unsigned zero) const {
    equal("total", n, 0, total, n);
    equal("swapped", n, 0, swapped, swap);
    equal("via half", n, 0, via, half);
    const unsigned expected[rules] = {0, in, out, lost, cap, nan, zero};
    for (unsigned r = 1; r < rules; ++r) equal("mutation", n, r, changed[r], expected[r]);
  }
};

constexpr uint32_t extra[] = {
    0, 0x3f000000, 0x3f800000, 0x3fc00000, 0x40000000, 0x40400000, 0x40800000, 0x40c00000,
    1, 0x007fffff, 0x00800000, 0x40bfffff, 0x40c00001, 0x477fe000, 0x477ff000,
    0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff};
constexpr uint32_t mid[] = {
    0x3e800000, 0x3f400000, 0x3fa00000, 0x3fe00000, 0x40200000, 0x40600000, 0x40a00000};
static_assert(sizeof extra / sizeof *extra == 20 && sizeof mid / sizeof *mid == 7);

void exercise() {
  Sample anchors[16], compact[82];
  for (unsigned i = 0; i < 16; ++i) {
    anchors[i] = Sample(extra[i % 8] | ((i / 8) << 31));
    equal("endpoint", anchors[i].word, 0, anchors[i].code[even], i);
  }
  Counts sweep, cross;
  unsigned used = 0;
  const auto visit = [&](uint32_t x, bool keep) {
    const Sample s(x);
    if (keep) compact[used++] = s;
    for (const Sample& anchor : anchors) {
      sweep.check(s, anchor);
      sweep.check(anchor, s);
    }
  };
  for (unsigned sign = 0; sign < 2; ++sign) {
    const uint32_t mask = sign << 31;
    for (uint32_t u : extra) visit(mask | u, true);
    for (unsigned k = 0; k < 7; ++k) {
      // The half midpoint's rounding cell extends 4096 binary32 steps
      // to either side, inclusive. Also check one beyond each edge.
      for (int d = -4097; d <= 4097; ++d) {
        const uint32_t x = mask | uint32_t(int(mid[k]) + d);
        const unsigned expected = sign * 8 + k + (d > 0 || (d == 0 && k % 2));
        equal("midpoint band", x, k, oracle(x, even), expected);
        const bool flips = k % 2 ? d < 0 && d >= -4096 : d > 0 && d <= 4096;
        const unsigned indirect = cvt_rn_satfinite_e2m1x2_f16x2(half_rn(x));
        equal("double rounding", x, k, indirect, flips ? sign * 8 + k + k % 2 : expected);
        visit(x, d >= -1 && d <= 1);
      }
    }
  }
  equal("compact size", 0, 0, used, 82);
  for (const Sample& a : compact)
    for (const Sample& b : compact) cross.check(a, b);

  // A pair differs if either source changes. The cap at 4 also breaks
  // both signed 6 anchors, and unsigned zero breaks the -0 anchor.
  sweep.verify(3672640, 3443100, 1835008, 192, 256, 320, 688904, 96, 352600);
  cross.verify(6724, 6188, 2100, 948, 1248, 1540, 2368, 483, 948);
}
}  // namespace

int main() {
  exercise();
  puts("3672640 anchored pairs, 6724 crossed pairs, 57344 double-rounding words, 8 controls");
}
