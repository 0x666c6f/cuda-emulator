// SPDX-License-Identifier: Apache-2.0
// ldexp_edges PAIRS [wrong]    ldexpf, scalbnf and scalblnf and their overloads against a GB10's answers at the ends of the range and for exponents past it, past an int too: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "ldexp_edges PAIRS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned w, want[2];
  long n;
  char mark[8];
  while ((read = std::fscanf(f, "%x %ld %x %x %7s", &w, &n, &want[0], &want[1], mark)) == 5) {
    const float x = number(w);
    const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
    float is[9] = {scalblnf(x, n), scalbln(x, n), std::scalbln(x, n)};
    int count = 3;
    if (n >= INT_MIN && n <= INT_MAX) {
      const int k = int(n);
      for (const float r : {ldexpf(x, k), ldexp(x, k), std::ldexp(x, k), scalbnf(x, k), scalbn(x, k), std::scalbn(x, k)}) is[count++] = r;
    }
    for (int k = 0; k < count; ++k) {
      ++answers;
      if (code(is[k]) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%08X, %ld) is %08X, not %08X (%s)\n", k < 3 ? "scalblnf" : k < 6 ? "ldexpf" : "scalbnf", w, n, code(is[k]), right, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
