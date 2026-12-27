// SPDX-License-Identifier: Apache-2.0
// Test-only bit sets. Never supply an approximate reciprocal to the emulator.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "cuda_emu.h"

static void envelope(uint32_t x) {
  constexpr uint32_t hidden = 1u << 23, infinity = 0x7f800000u;
  const uint32_t a = x & 0x7fffffffu, sign = x ^ a;
  if (a > infinity) { puts("NaN"); return; }
  if (a == infinity) { printf("%08x\n", sign); return; }
  if (a < hidden) { printf("%08x\n", sign | infinity); return; }

  // |x| = m * 2^(E-150). Express its exact reciprocal in units of the
  // spacing of the result, clamped to 2^-149 in the subnormal range.
  const int E = int(a >> 23);
  const uint32_t m = hidden | (a & (hidden - 1));
  const int binade = (m == hidden ? 127 : 126) - E;
  const int step = binade > -126 ? binade - 23 : -149;
  const uint64_t n = uint64_t{1} << (150 - E - step);
  const uint32_t q = uint32_t(n / m);
  const uint64_t twice = 2 * (n % m);
  const uint32_t rounded = q + (twice > m || (twice == m && (q & 1)));
  const uint32_t base = binade > -126 ? uint32_t(binade + 126) << 23 : 0;
  const uint32_t center = base + rounded;
  // Include adjacent encodings and also a full unit below an exact power
  // of two, where there are two half-size steps (except at the floor).
  const uint32_t below = (m == hidden && binade > -126) ? 2 : 1;
  uint32_t previous = ~0u;
  for (uint32_t i = center - below; i <= center + 1; ++i) {
    const uint32_t out = sign | (i < hidden ? 0u : i);
    if (out != previous) printf("%s%08x", previous == ~0u ? "" : " ", out);
    previous = out;
  }
  putchar('\n');
}

int main(int argc, char** argv) {
  uint32_t x;
  if (argc == 2 && !strcmp(argv[1], "trap") && scanf("%x", &x) == 1) {
    float a;
    memcpy(&a, &x, sizeof a);
    printf("%a\n", ::rcp_in_range(a));  // unchanged common.cuh, must stop at asm
    return 2;
  }
  if (argc != 1) return 2;
  while (scanf("%x", &x) == 1) envelope(x);
  return 0;
}
