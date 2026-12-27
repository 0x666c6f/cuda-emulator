// SPDX-License-Identifier: Apache-2.0
// in_range.h by itself.
//   op scan        every significand, then every exponent of the range: the open ones, and counts
//   op allowed     for "name bits" lines on stdin, the results the ISA allows
//   op NAME BITS   one call of a helper, which may stop
#include "cuda_emu.h"
#include "in_range.h"
#include <stdio.h>
#include <stdlib.h>
#include <string>

using namespace in_range;

// The correctly rounded answers, from integers alone. y = Y / 2^23, Y from 2^23 up to 2^24 (rcp) or 2^25 (sqrt).
static uint32_t rcp_nearest(uint64_t Y) {
  const uint64_t q = ((1ull << 48) / Y + 1u) >> 1;  // of 2^-24
  return q == 1u << 24 ? 0x3F800000u : 0x3F000000u + (uint32_t)(q - (1u << 23));
}
static uint32_t sqrt_nearest(uint64_t Y) {
  uint64_t s = 0;
  for (uint64_t b = 1u << 24; b; b >>= 1)
    if ((s + b) * (s + b) <= Y << 25) s += b;       // of 2^-24
  return 0x3F800000u + (uint32_t)(((s + 1u) >> 1) - (1u << 23));
}

// The same answer, or none, at y * 2^e as at y: scaled by 2^back.
template <float (*helper)(float), Allowed (*allowed)(float)>
static bool alike(float y, int e, int back, float sign) {
  const float far = sign * ldexpf(y, e);
  float near, at;
  const bool a = determined<helper>(y, allowed(y), &near), b = determined<helper>(far, allowed(far), &at);
  if (a == b && (!a || bits(at) == bits(sign * ldexpf(near, back)))) return true;
  printf("\nnot scaled %a\n", far);
  return false;
}

static int scan() {
  uint32_t few = 9, many = 0, open_rcp[4096], n = 0;
  auto count = [&](const Allowed& a) { if ((uint32_t)a.n < few) few = a.n; if ((uint32_t)a.n > many) many = a.n; };
  float z;
  for (uint32_t m = 0; m < 1u << 23; m++) {
    const float y = number(0x3F800000u + m);
    const Allowed a = rcp_allowed(y);
    count(a);
    if (!determined<source::rcp_in_range>(y, a, &z)) { if (n < 4096) open_rcp[n] = m; n++; }
    else if (bits(z) != rcp_nearest((1u << 23) + m)) { printf("wrong rcp %08x\n", bits(y)); return 1; }
  }
  printf("rcp %u %u %u", few, many, n);
  for (uint32_t i = 0; i < n && i < 4096; i++) printf(" %08x", 0x3F800000u + open_rcp[i]);
  few = 9, many = 0;
  uint32_t open_sqrt[4096], k = 0;
  for (uint32_t m = 0; m < 1u << 24; m++) {
    const float y = number(0x3F800000u + m);
    const Allowed a = rsqrt_allowed(y);
    count(a);
    if (!determined<source::sqrt_in_range>(y, a, &z)) { if (k < 4096) open_sqrt[k] = m; k++; }
    else if (bits(z) != sqrt_nearest((uint64_t)((1u << 23) + (m & 0x7FFFFFu)) << (m >> 23))) { printf("\nwrong sqrt %08x\n", bits(y)); return 1; }
  }
  printf("\nsqrt %u %u %u", few, many, k);
  for (uint32_t i = 0; i < k && i < 4096; i++) printf(" %08x", 0x3F800000u + open_sqrt[i]);
  if (n > 4096 || k > 4096) return 0;                 // not the helpers: no need to look further
  // Exponents: the same answers, scaled. The open significands, the ends of a binade and a thousand between them.
  uint64_t scaled = 0;
  for (int e = -60; e <= 100; e++) {
    for (uint32_t i = 0; i < 1003u + n + k; i++) {
      const uint32_t m = i < 1000u ? i * 8389u : i < 1003u ? (i == 1000u ? 0u : i == 1001u ? 1u : 0x7FFFFFu)
                       : i < 1003u + n ? open_rcp[(i - 1003u) % 4096u] : open_sqrt[(i - 1003u - n) % 4096u] & 0x7FFFFFu;
      const float y = number(0x3F800000u + m);
      if (e == 100 && m != 0) continue;
      for (float sign : {1.0f, -1.0f})
        if (scaled++, !alike<source::rcp_in_range, rcp_allowed>(y, e, -e, sign)) return 1;
      const int odd = e & 1;
      if (scaled++, !alike<source::sqrt_in_range, rsqrt_allowed>(ldexpf(y, odd), e - odd, (e - odd) / 2, 1.0f)) return 1;
    }
  }
  printf("\nscaled %llu\n", (unsigned long long)scaled);
  return 0;
}

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "";
  char name[8];
  uint32_t u;
  if (what == "scan") return scan();
  if (what == "allowed") {
    while (scanf("%7s %x", name, &u) == 2) {
      const Allowed a = name[1] == 'c' ? rcp_allowed(number(u)) : rsqrt_allowed(number(u));
      for (int i = 0; i < a.n; i++) printf("%08x%c", bits(a.r[i]), i + 1 < a.n ? ' ' : '\n');
    }
    return 0;
  }
  if (argc != 3) return 2;
  const float y = number((uint32_t)strtoul(argv[2], nullptr, 16));
  const float z = what == "rcp" ? in_range::rcp_in_range(y) : what == "sqrt" ? in_range::sqrt_in_range(y)
                : what == "raw-rcp" ? ::rcp_in_range(y) : what == "raw-sqrt" ? ::sqrt_in_range(y) : (exit(2), 0.0f);
  printf("%08x\n", bits(z));
  return 0;
}
