// SPDX-License-Identifier: Apache-2.0
// scalbn_double PAIRS [wrong]    scalbn, ldexp and scalbln of a double against a GB10's answers at the ends of the range and for exponents past it, past an int too: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include "device_math.h"

typedef unsigned long long U;
static_assert(std::is_same<decltype(scalbn(1.0, 1)), double>::value && std::is_same<decltype(std::ldexp(1, 1)), double>::value && std::is_same<decltype(scalbn(1.0f, 1)), float>::value, "the overloads");
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "scalbn_double PAIRS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  U w, want;
  long n;
  char mark[8];
  while ((read = std::fscanf(f, "%llx %ld %llx %7s", &w, &n, &want, mark)) == 4) {
    const double x = number(w);
    want ^= U(argc == 3);
    double is[6] = {scalbln(x, n), std::scalbln(x, n)};
    int count = 2;
    if (n >= INT_MIN && n <= INT_MAX)
      for (const double r : {scalbn(x, int(n)), std::scalbn(x, int(n)), ldexp(x, int(n)), std::ldexp(x, int(n))}) is[count++] = r;
    for (int k = 0; k < count; ++k) {
      ++answers;
      if (code(is[k]) == want) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%016llX, %ld) is %016llX, not %016llX (%s)\n", k < 2 ? "scalbln" : k < 4 ? "scalbn" : "ldexp", w, n, code(is[k]), want, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
