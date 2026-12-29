// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include "e4m3x2.h"
#include "tensor_inputs.h"

namespace {
using U = uint32_t;
using Tick = uint64_t;
using emu::cvt_rn_f16x2_e4m3x2;
using emu::cvt_rn_satfinite_e4m3x2_f16x2;
using emu::cvt_rn_satfinite_e4m3x2_f32;

static_assert(cvt_rn_satfinite_e4m3x2_f32(0x3f880001, 0xbf97ffff) == 0x39b9);
static_assert(cvt_rn_satfinite_e4m3x2_f16x2(0x3c40bcc0) == 0x38ba);
static_assert(cvt_rn_satfinite_e4m3x2_f32(0x3a800000, 0xba800001) == 0x0081);
static_assert(cvt_rn_satfinite_e4m3x2_f16x2(0xfc007c00) == 0xfe7e);
static_assert(cvt_rn_f16x2_e4m3x2(0x807e) == 0x80005f00);
static_assert(cvt_rn_f16x2_e4m3x2(0xff01) == 0x7fff1800);

void check(const char* label, U x, U got, U want) {
  if (got == want) return;
  std::fprintf(stderr, "%s input=%08x got=%08x want=%08x\n", label, x, got, want);
  std::exit(1);
}

// Integer distances on two finite positive lattices. A tick is 2^-34,
// one FP32 step just below the first E4M3 midpoint.
Tick fp8[127], fp16[31744];

void init() {
  for (U i = 0; i < 127; ++i) {
    const U e = i / 8, f = i % 8;
    fp8[i] = e ? Tick(8 + f) << (24 + e) : Tick(f) << 25;
  }
  for (U i = 0; i < 31744; ++i) {
    const U e = i / 1024, f = i % 1024;
    fp16[i] = e ? Tick(1024 + f) << (9 + e) : Tick(f) << 10;
  }
}

struct Pick {
  U code;
  bool tie;
};

template <unsigned N>
Pick closest(const Tick (&table)[N], Tick x) {
  const U p = U(std::lower_bound(table, table + N, x) - table);
  if (!p) return {0, false};
  if (p == N) return {N - 1, false};
  const Tick left = x - table[p - 1], right = table[p] - x;
  return {left < right || (left == right && (p & 1)) ? p - 1 : p, left == right};
}

U raw_float(Tick x) {
  U exp = 116;
  while (x >= (1u << 24)) {
    if (x % 2) std::abort();
    x /= 2;
    ++exp;
  }
  if (x < (1u << 23)) std::abort();
  return exp * 0x800000u + U(x) - 0x800000u;
}

// Below this grid we sample only zero, subnormals and the first normal
// FP32 value. All are zero even when rounded to binary16 first.
Tick sampled(U x) {
  if (x <= 0x00800000u) return 0;
  const U exp = x >> 23;
  if (exp < 116 || exp > 135) std::abort();
  return Tick(0x800000 + x % 0x800000) << (exp - 116);
}

struct Counts {
  U n = 0, swaps = 0, inward = 0, outward = 0, flush = 0;
  U negzero = 0, overflow = 0, nans = 0, via = 0;
};

void sample(Counts& c, U raw, bool single, bool differs = false) {
  const U m = raw & (single ? 0x7fffffffu : 0x7fffu);
  const bool neg = m != raw, nan = m > (single ? 0x7f800000u : 0x7c00u);
  const bool overflow = !nan && m > (single ? 0x43e80000u : 0x5f40u);
  // Only max finite FP32 and infinity lie beyond the sampled grid at the top.
  const bool huge = single && m >= 0x7f7fffffu;
  const bool limit = huge || (!single && m == 0x7c00);
  const Tick value = nan || limit ? 0 : (single ? sampled(m) : fp16[m]);
  Pick p = {127, false};
  if (!nan) p = limit ? Pick{126, false} : closest(fp8, value);
  const U want = p.code + (neg && !nan ? 128 : 0);
  // Opposite-sign anchors +1 and -2. Neither aliases either NaN.
  const U anchor = neg ? 0x38 : 0xc0, h = neg ? 0x3c00 : 0xc000;
  const U f = neg ? 0x3f800000 : 0xc0000000;
  const U hi = single ? cvt_rn_satfinite_e4m3x2_f32(raw, f) : cvt_rn_satfinite_e4m3x2_f16x2(raw * 65536 + h);
  const U lo = single ? cvt_rn_satfinite_e4m3x2_f32(f, raw) : cvt_rn_satfinite_e4m3x2_f16x2(h * 65536 + raw);
  check("high NaN class", raw, ((hi >> 8) & 127) == 127, nan);
  check("low NaN class", raw, (lo & 127) == 127, nan);
  check(single ? "FP32 high" : "FP16 high", raw, hi, want * 256 + anchor);
  check(single ? "FP32 low" : "FP16 low", raw, lo, anchor * 256 + want);
  ++c.n;
  c.swaps += 2 * (hi != lo);
  c.inward += p.tie && value < fp8[p.code];
  c.outward += p.tie && value > fp8[p.code];
  c.flush += p.code >= 1 && p.code <= 7;
  c.negzero += want == 128;
  c.overflow += overflow;
  c.nans += nan;
  if (single) {
    U tmp = nan ? 0x7fff : huge ? 0x7c00 : closest(fp16, value).code;
    if (neg) tmp |= 0x8000;
    const U indirect = cvt_rn_satfinite_e4m3x2_f16x2(h * 65536 + tmp);
    check("via binary16", raw, indirect != lo, differs);
    c.via += indirect != lo;
  }
}

void totals(const Counts& c, U n, U flush, U negzero, U overflow, U nan, U via) {
  check("words", n, c.n, n);
  check("swap", n, c.swaps, 2 * n);
  check("tie toward zero", n, c.inward, 126);
  check("tie away", n, c.outward, 126);
  check("flush results", n, c.flush, flush);
  check("erase negative zero", n, c.negzero, negzero);
  check("nonsaturating overflow", n, c.overflow, overflow);
  check("clamp NaNs", n, c.nans, nan);
  check("via binary16 count", n, c.via, via);
}

void narrow() {
  check("zero midpoint", 0, raw_float(fp8[1] / 2), 0x3a800000);
  check("first normal", 8, raw_float(fp8[8]), 0x3c800000);
  check("maximum", 126, raw_float(fp8[126]), 0x43e00000);
  Counts half, single;
  for (U h = 0; h < 65536; ++h) sample(half, h, false);
  totals(half, 65536, 7934, 5121, 14720, 2046, 0);
  for (U sign : {0u, 0x80000000u}) {
    for (U i = 0; i < 126; ++i) {
      const U mid = raw_float((fp8[i] + fp8[i + 1]) / 2);
      for (int d : {-4097, -4096, -1, 0, 1, 4096, 4097}) {
        const bool flips = (i & 1) ? (d == -1 || d == -4096) : (d == 1 || d == 4096);
        sample(single, sign | U(int(mid) + d), true, flips);
      }
    }
    for (U i = 1; i < 127; ++i)
      for (int d : {-1, 0, 1}) sample(single, sign | U(int(raw_float(fp8[i])) + d), true);
    for (U m : {0u, 1u, 0x007fffffu, 0x00800000u, 0x43e7ffffu, 0x43e80000u,
                0x43e80001u, 0x7f7fffffu, 0x7f800000u, 0x7f800001u, 0x7fc12345u, 0x7fffffffu})
      sample(single, sign | m, true);
  }
  totals(single, 2544, 138, 8, 6, 6, 504);
}

U expand(U code) {
  if (code % 128 == 127) return 0x7fff;
  const Tick value = fp8[code % 128];
  const U h = closest(fp16, value).code;
  if (fp16[h] != value) std::abort();
  return h + (code >= 128 ? 32768 : 0);
}

void widen() {
  U swaps = 0, nans = 0, changed = 0;
  for (U x = 0; x < 65536; ++x) {
    const U hi = x / 256, lo = x % 256;
    const U got = cvt_rn_f16x2_e4m3x2(uint16_t(x));
    const bool nan = hi % 128 == 127 || lo % 128 == 127;
    check("expand high NaN class", x, ((got >> 16) & 32767) > 31744, hi % 128 == 127);
    check("expand low NaN class", x, (got & 32767) > 31744, lo % 128 == 127);
    check("expand", x, got, 65536 * expand(hi) + expand(lo));
    if (!nan) check("finite entry", x, emu::tensor_inputs::e4m3x2_to_f16x2(x), got);
    swaps += got != 65536 * expand(lo) + expand(hi);
    nans += nan;
    const U packed = cvt_rn_satfinite_e4m3x2_f16x2(got);
    check("return", x, packed, 256 * (hi == 255 ? 127 : hi) + (lo == 255 ? 127 : lo));
    changed += packed != x;
  }
  check("expand swapped", 0, swaps, 65278);
  check("NaN pairs", 0, nans, 1020);
  check("nonidentity returns", 0, changed, 511);
}
}  // namespace

int main() {
  init();
  narrow();
  widen();
  std::puts("131072 half and 5088 FP32 pairs, 504 via-half differences, 65536 expansions and returns");
}
