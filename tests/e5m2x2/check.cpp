// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include "e5m2x2.h"

namespace {
using U = uint32_t;
using Tick = uint64_t;
using emu::cvt_rn_f16x2_e5m2x2;
using emu::cvt_rn_satfinite_e5m2x2_f16x2;
using emu::cvt_rn_satfinite_e5m2x2_f32;

static_assert(cvt_rn_satfinite_e5m2x2_f32(0x3f900001, 0xbfafffff) == 0x3dbd);
static_assert(cvt_rn_satfinite_e5m2x2_f16x2(0x3c80bd80) == 0x3cbe);
static_assert(cvt_rn_satfinite_e5m2x2_f32(0x37000001, 0xb7bfffff) == 0x0181);
static_assert(cvt_rn_satfinite_e5m2x2_f16x2(0x00808180) == 0x0082);
static_assert(cvt_rn_satfinite_e5m2x2_f16x2(0xfc007c00) == 0xfb7b);
static_assert(cvt_rn_f16x2_e5m2x2(0xfc80) == 0xfc008000);

void check(const char* label, U x, U got, U want) {
  if (got == want) return;
  std::fprintf(stderr, "%s input=%08x got=%08x want=%08x\n", label, x, got, want);
  std::exit(1);
}

// Independent positive lattices in units of 2^-41. Include the predecessor
// of the smallest E5M2 midpoint. Even binary16 subnormals have integral ticks.
Tick half_values[31744], values[124];

void init() {
  for (U i = 0; i < 31744; ++i) {
    const U e = i / 1024, f = i % 1024;
    half_values[i] = e ? Tick(1024 + f) << (16 + e) : Tick(f) << 17;
  }
  for (U i = 0; i < 124; ++i) {
    const U e = i / 4, f = i % 4;
    values[i] = e ? Tick(4 + f) << (24 + e) : Tick(f) << 25;
  }
}

struct Choice {
  U code;
  bool tie;
};

template <unsigned N>
Choice nearest(const Tick (&table)[N], Tick x) {
  const U p = U(std::lower_bound(table, table + N, x) - table);
  if (!p) return {0, false};
  if (p == N) return {N - 1, false};
  const Tick left = x - table[p - 1], right = table[p] - x;
  return {left < right || (left == right && (p & 1)) ? p - 1 : p, left == right};
}

U as_float(Tick x) {
  U exp = 127 - 41 + 23;  // 24-bit significand before right shifts
  while (x >= (1u << 24)) {
    if (x % 2) std::abort();
    x /= 2;
    ++exp;
  }
  if (x < (1u << 23)) std::abort();
  return exp * 0x800000u + U(x) - 0x800000u;
}

Tick sampled_magnitude(U m) {
  // All sampled nonzero values outside the tick domain round to zero
  // even in the via-half control, or are handled as specials first.
  if (m <= 0x00800000u) return 0;
  const U exp = m >> 23;
  if (exp < 109 || exp > 142) std::abort();
  return Tick(0x800000 + m % 0x800000) << (exp - 109);
}

struct Counts {
  U words = 0, swaps = 0, inward = 0, outward = 0, flush = 0;
  U negzero = 0, overflow = 0, nans = 0, indirect = 0;
};

void sample(Counts& c, U raw, bool fp, bool mismatch = false) {
  const bool neg = raw >> (fp ? 31 : 15);
  const U m = raw & (fp ? 0x7fffffffu : 0x7fffu);
  const bool nan = m > (fp ? 0x7f800000u : 0x7c00u);
  const bool overflow = !nan && m >= (fp ? 0x47700000u : 0x7b80u);
  const Tick x = nan || overflow ? 0 : fp ? sampled_magnitude(m) : half_values[m];
  const Choice ref = nan ? Choice{127, false} : overflow ? Choice{123, false} : nearest(values, x);
  const U want = (neg && !nan ? 128 : 0) + ref.code;

  // Opposite-sign anchor in each orientation. Neither can alias a NaN.
  const U anchor = neg ? 0x3c : 0xc0, h = neg ? 0x3c00 : 0xc000;
  const U f = neg ? 0x3f800000 : 0xc0000000;
  const U hi = fp ? cvt_rn_satfinite_e5m2x2_f32(raw, f) : cvt_rn_satfinite_e5m2x2_f16x2(raw * 65536 + h);
  const U lo = fp ? cvt_rn_satfinite_e5m2x2_f32(f, raw) : cvt_rn_satfinite_e5m2x2_f16x2(h * 65536 + raw);
  check("high NaN class", raw, ((hi >> 8) & 127) > 124, nan);
  check("low NaN class", raw, (lo & 127) > 124, nan);
  check(fp ? "FP32 high" : "FP16 high", raw, hi, want * 256 + anchor);
  check(fp ? "FP32 low" : "FP16 low", raw, lo, anchor * 256 + want);
  ++c.words;
  c.swaps += 2 * (hi != lo);
  c.inward += ref.tie && x < values[ref.code];
  c.outward += ref.tie && x > values[ref.code];
  c.flush += ref.code >= 1 && ref.code <= 3;
  c.negzero += want == 128;
  c.overflow += overflow;
  c.nans += nan;
  if (fp) {
    // RN to binary16 by distance, then use the real packed half entry.
    // Between 61440 and 65520 we still need the finite binary16 value.
    U tmp = 0;
    if (nan) tmp = 0x7fff;
    else if (m >= 0x477ff000u) tmp = 0x7c00;
    else tmp = nearest(half_values, sampled_magnitude(m)).code;
    if (neg) tmp |= 0x8000;
    const U via = cvt_rn_satfinite_e5m2x2_f16x2(h * 65536 + tmp);
    check("via half differs", raw, via != lo, mismatch);
    c.indirect += via != lo;
  }
}

void totals(const Counts& c, U n, U flush, U negzero, U overflow, U nan, U via) {
  check("words", n, c.words, n);
  check("swap", n, c.swaps, 2 * n);
  check("ties inward", n, c.inward, 122);
  check("ties outward", n, c.outward, 124);
  check("flush subnormal results", n, c.flush, flush);
  check("erase negative zero", n, c.negzero, negzero);
  check("round to infinity", n, c.overflow, overflow);
  check("clamp NaNs", n, c.nans, nan);
  check("via binary16", n, c.indirect, via);
}

void narrow() {
  check("first midpoint", 0, as_float(values[1] / 2), 0x37000000);
  check("first normal", 4, as_float(values[4]), 0x38800000);
  check("last finite", 123, as_float(values[123]), 0x47600000);
  Counts half, single;
  for (U x = 0; x < 65536; ++x) sample(half, x, false);
  totals(half, 65536, 1534, 129, 258, 2046, 0);
  for (U sign : {0u, 0x80000000u}) {
    for (U i = 0; i < 123; ++i) {
      const U mid = as_float((values[i] + values[i + 1]) / 2);
      // All FP32 words rounding to the midpoint in binary16, plus
      // one extra on each side. The first midpoint is a binade edge.
      const int below = i == 0 ? 65536 : i == 1 ? 16384 : i < 4 ? 8192 : 4096;
      const int above = i == 0 ? 32768 : below;
      for (int d = -below - 1; d <= above + 1; ++d) {
        const bool flips = (i & 1) ? (d < 0 && d >= -below) : (d > 0 && d <= above);
        sample(single, sign | U(int(mid) + d), true, flips);
      }
    }
    for (U i = 1; i < 124; ++i) {
      const U exact = as_float(values[i]);
      for (int d : {-1, 0, 1}) sample(single, sign | U(int(exact) + d), true);
    }
    for (U m : {0u, 1u, 0x007fffffu, 0x00800000u, 0x476fffffu, 0x47700000u, 0x47700001u,
                0x477fe000u, 0x477ff000u, 0x7f7fffffu, 0x7f800000u, 0x7f800001u, 0x7fc12345u, 0x7fffffffu})
      sample(single, sign | m, true);
  }
  totals(single, 2278880, 180258, 65542, 12, 6, 1105920);
}

U expand(U x) {
  const U m = x % 128;
  if (m > 124) return 0x7fff;
  const U half = m == 124 ? 0x7c00 : nearest(half_values, values[m]).code;
  return (x >= 128 ? 32768 : 0) + half;
}

U back(U x) {
  if (x % 128 > 124) return 127;
  return x % 128 == 124 ? x - 1 : x;
}

void widen() {
  U swaps = 0, clamped = 0, classified = 0, changed = 0;
  for (U x = 0; x < 65536; ++x) {
    const U hi = x / 256, lo = x % 256;
    const U got = cvt_rn_f16x2_e5m2x2(uint16_t(x));
    const bool nan = hi % 128 > 124 || lo % 128 > 124;
    check("expand high NaN class", x, ((got >> 16) & 32767) > 31744, hi % 128 > 124);
    check("expand low NaN class", x, (got & 32767) > 31744, lo % 128 > 124);
    check("expand", x, got, 65536 * expand(hi) + expand(lo));
    swaps += got != 65536 * expand(lo) + expand(hi);
    clamped += hi % 128 == 124 || lo % 128 == 124;
    classified += nan;
    const U packed = cvt_rn_satfinite_e5m2x2_f16x2(got);
    check("narrow again", x, packed, 256 * back(hi) + back(lo));
    changed += packed != x;
  }
  check("unpack swapped", 0, swaps, 65250);
  check("unpack clamped infinities", 0, clamped, 1020);
  check("NaN pairs", 0, classified, 3036);
  check("nonidentity round trips", 0, changed, 3535);
}
}  // namespace

int main() {
  init();
  narrow();
  widen();
  std::puts("131072 half and 4557760 FP32 pairs, 1105920 via-half differences, 65536 packed expansions and returns");
}
