// SPDX-License-Identifier: Apache-2.0
// Manual exhaustive check against the same bit construction checked on GB10.
#include "rounding.h"
#include <cstdio>

static uint64_t integral(unsigned x) {
  if (!x) return 0;
  const unsigned top = 31 - __builtin_clz(x);
  return (uint64_t(top + 1022) << 52) + (uint64_t(x) << (52 - top));
}

static uint64_t wide(unsigned x) {
  const uint64_t sign = uint64_t(x >> 31) << 63;
  const unsigned e = (x >> 23) & 255, f = x & 0x7fffff;
  if (!e) return sign | (f ? integral(f) - (149ull << 52) : 0);
  if (e == 255) return sign | 0x7ff0000000000000ull | (uint64_t(f) << 29) | (f ? 1ull << 51 : 0);
  return sign | (uint64_t(e + 896) << 52) | (uint64_t(f) << 29);
}

int main() {
  uint64_t errors = 0;
#pragma omp parallel for reduction(+:errors)
  for (uint64_t i = 0; i < (1ull << 32); ++i) {
    const unsigned w = unsigned(i);
    const bool neg = w >> 31;
    const uint64_t s = (uint64_t(neg) << 63) | integral(neg ? 0u - w : w);
    errors += emu::bits<uint64_t>(int2double(int(w))) != s;
    errors += emu::bits<uint64_t>(uint2double(w)) != integral(w);
    errors += emu::bits<uint64_t>(float2double(emu::bits<float>(w))) != wide(w);
  }
  std::printf("3 x 4294967296 exact widenings, %llu differences\n", (unsigned long long)errors);
  return errors != 0;
}
