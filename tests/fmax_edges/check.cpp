// SPDX-License-Identifier: Apache-2.0
// fmax_edges PAIRS [wrong]    fmaxf, fminf and their overloads against a GB10's answers for zeros, neighbors, subnormal numbers, infinities and NaNs: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "fmax_edges PAIRS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, y, high[2], low[2];
  char mark[8];
  while ((read = std::fscanf(f, "%x %x %x %x %x %x %7s", &x, &y, &high[0], &high[1], &low[0], &low[1], mark)) == 7) {
    const float a = number(x), b = number(y), is[] = {fmaxf(a, b), fmax(a, b), std::fmax(a, b), fminf(a, b), fmin(a, b), std::fmin(a, b)};
    for (int k = 0; k < 6; ++k) {
      const unsigned right = (k < 3 ? high : low)[emu::fast_math::kFtz] ^ unsigned(argc == 3);
      ++answers;
      if (code(is[k]) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%08X, %08X) is %08X, not %08X (%s)\n", k < 3 ? "fmaxf" : "fminf", x, y, code(is[k]), right, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
