// SPDX-License-Identifier: Apache-2.0
// hypot_scale PAIRS [wrong]    hypotf and its overloads against a GB10's answers where a plain square overflows or gets subnormal and the length does not: see README.md. wrong: each expected word with its last
// bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "hypot_scale PAIRS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned at, x, y, want[2];
  char kind[24];
  while ((read = std::fscanf(f, "%x %x %x %x %x %23s", &at, &x, &y, &want[0], &want[1], kind)) == 6) {
    const float a = number(x), b = number(y);
    const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
    for (const float r : {hypotf(a, b), hypot(a, b), std::hypot(a, b)}) {
      ++answers;
      if (code(r) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "hypotf(%08X, %08X) is %08X, not %08X (%s, set %08X)\n", x, y, code(r), right, kind, at);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
