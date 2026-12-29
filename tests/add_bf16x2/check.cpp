// SPDX-License-Identifier: Apache-2.0
#include "add_bf16x2.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cfenv>
#include <limits>

using U = uint32_t;
using emu::add_rn_bf16x2;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(add_rn_bf16x2(0x80000001, 0x8000007f) == 0x80000080);
static_assert(add_rn_bf16x2(0x3f813f80, 0x3b803b80) == 0x3f823f80);
static_assert(add_rn_bf16x2(0x7f80ff80, 0xff807f80) == 0x7fff7fff);

static float as_float(U w) {
  float v;
  std::memcpy(&v, &w, sizeof v);
  return v;
}

static U as_word(float x) {
  U w;
  std::memcpy(&w, &x, sizeof w);
  return w;
}

// A finite BF16 sum near a rounding boundary needs at most 18 bits:
// through exponent gap 9 the aligned integer fits in 18 bits. Beyond
// that gap the smaller operand is at most 255/1024 ulp, strictly short
// of the closest midpoint even after FP32 rounding. At the FP32 overflow
// threshold a BF16 overflow is already certain. Require RN and gradual underflow.
static U reference(U a, U b) {
  const U w = as_word(as_float(a << 16) + as_float(b << 16));
  if ((w & 0x7fffffff) > 0x7f800000) return 0x7fff;
  const U discarded = w & 65535, top = w >> 16;
  return top + (discarded > 32768 || (discarded == 32768 && (top & 1)));
}

static U pack(U h, U l) { return (h << 16) | l; }

static void check(U a, U b, U want) {
  const U got = add_rn_bf16x2(a, b);
  if (got != want) {
    std::fprintf(stderr, "%08x + %08x got %08x want %08x\n", a, b, got, want);
    std::exit(1);
  }
}

static void pair(U a, U b) {
  const U x = (a * 40503u + 17) & 65535, y = (b * 109u + 12345) & 65535;
  check(pack(x, a), pack(y, b), pack(reference(x, y), reference(a, b)));
}

int main(int argc, char** argv) {
  if (std::fegetround() != FE_TONEAREST || reference(1, 1) != 2) return 2;
  if (argc == 3) {
    // Optional sweep. Both high-half affine maps are permutations modulo 65536.
    const U begin = std::strtoul(argv[1], nullptr, 10), end = std::strtoul(argv[2], nullptr, 10);
    if (begin >= end || end > 65536) return 2;
    for (U a = begin; a < end; ++a)
      for (U b = 0; b < 65536; ++b) pair(a, b);
    std::printf("%u %u %llu packed checks\n", begin, end, 65536ull * (end - begin));
    return 0;
  }
  if (argc != 1) return 2;
  // Form the two low nibbles of bytes 0 and 2 as BF16 values 128+c.
  // The independent expectation starts from the signed integer c-z.
  U swaps = 0;
  for (int z = 0; z < 16; ++z)
    for (int h = 0; h < 16; ++h)
      for (int l = 0; l < 16; ++l) {
        const U a = 0x43004300u | pack(h, l), b = 0xc300c300u | pack(z, z);
        const U want = pack(as_word(float(h-z)) >> 16, as_word(float(l-z)) >> 16);
        check(a, b, want);
        swaps += add_rn_bf16x2(0x43004300u | pack(l, h), b) != want;
      }
  if (swaps != 3840) return 3;
  const U anchors[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x8080, 0x3b80,
                       0x3f80, 0xbf80, 0x3f81, 0x7f7f, 0xff7f, 0x7f80, 0xff80,
                       0x7f81, 0x7fc0, 0xffff};
  for (U a = 0; a < 65536; ++a) {
    for (U b : anchors) {
      pair(a, b);
      pair(b, a);
    }
    pair(a, a ^ 0x8000);
    pair(a, (a ^ 0x8000) + (a != 0x7fff));
  }
  // Keep the oracle out of these checks. Ties, overflow, subnormals,
  // cancellation, special values and sign must survive any host rounding mode.
  const int initial = std::fegetround();
  const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  for (int mode : modes) {
    if (std::fesetround(mode)) return 4;
    check(0x3f803f81, 0x3b803b80, 0x3f803f82);
    check(0x7f7fff7f, 0x7b80fb80, 0x7f80ff80);
    check(0x00018080, 0x007f0001, 0x0080807f);
    check(0x80003f80, 0x8000bf80, 0x80000000);
    check(0x7f818000, 0xff800000, 0x7fff0000);
    check(0x3f803f80, 0xbaffbb00, 0x3f803f80);
    check(0x3f80bf80, 0xbb013b01, 0x3f7fbf7f);
  }
  if (std::fesetround(initial)) return 4;
  std::puts("4096 zero-point pairs, 3840 swapped, 2490368 reference comparisons, 28 fixed checks");
}
