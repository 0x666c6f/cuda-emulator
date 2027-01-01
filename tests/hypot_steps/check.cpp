// SPDX-License-Identifier: Apache-2.0
// hypot_steps POINTS [wrong]    hypotf where the smaller number first shows, in both orders and with all signs, against a GB10's answers: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "hypot_steps POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned large, small, want;
  char kind[8];
  while ((read = std::fscanf(f, "%x %x %x %7s", &large, &small, &want, kind)) == 4) {
    want ^= unsigned(argc == 3);
    for (unsigned k = 0; k < 8; ++k) {
      unsigned a = large | (k & 1) << 31, b = small | (k & 2) << 30;
      if (k & 4) { const unsigned c = a; a = b, b = c; }
      const float x = number(a), y = number(b);
      for (const float r : {hypotf(x, y), hypot(x, y), std::hypot(x, y)}) {
        ++answers;
        if (code(r) == want) continue;
        ++refused;
        if (argc == 2) std::fprintf(stderr, "hypotf(%08X, %08X) is %08X, not %08X\n", a, b, code(r), want);
      }
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
