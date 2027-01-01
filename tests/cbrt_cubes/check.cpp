// SPDX-License-Identifier: Apache-2.0
// cbrt_cubes POINTS [wrong]    cbrtf at the cubes of whole numbers and beside them, for both signs, against a GB10's answers: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "cbrt_cubes POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want;
  char mark[8];
  while ((read = std::fscanf(f, "%x %x %7s", &x, &want, mark)) == 3) {
    want ^= unsigned(argc == 3);
    for (const unsigned turn : {0u, 0x80000000u}) {  // the table has the negative numbers
      const float a = number(x ^ turn);
      for (const float r : {cbrtf(a), cbrt(a), std::cbrt(a)}) {
        ++answers;
        if (code(r) == (want ^ turn)) continue;
        ++refused;
        if (argc == 2) std::fprintf(stderr, "cbrtf(%08X) is %08X, not %08X\n", x ^ turn, code(r), want ^ turn);
      }
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
