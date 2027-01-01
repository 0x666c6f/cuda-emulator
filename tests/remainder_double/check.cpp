// SPDX-License-Identifier: Apache-2.0
// remainder_double PAIRS [wrong]    remainder, fmod and remquo of doubles against a GB10's answers for ties, zeros, subnormal numbers, far exponents, infinities and NaNs: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include "device_math.h"

typedef unsigned long long U;
static_assert(std::is_same<decltype(remainder(1.0, 1.0f)), double>::value && std::is_same<decltype(std::fmod(1, 1)), double>::value && std::is_same<decltype(fmod(1.0f, 1.0f)), float>::value, "the overloads");
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "remainder_double PAIRS [wrong]\n"), 2;
  int read, answers = 0, refused = 0, quotient;
  U v, w, cut, nearest;
  char mark[8];
  while ((read = std::fscanf(f, "%llx %llx %llx %llx %d %7s", &v, &w, &cut, &nearest, &quotient, mark)) == 6) {
    const double x = number(v), y = number(w);
    cut ^= U(argc == 3), nearest ^= U(argc == 3);
    int q[] = {-9999, -9999};  // no answer has it, so a quotient that is not written is noticed
    const U is[] = {code(fmod(x, y)), code(std::fmod(x, y)), code(remainder(x, y)), code(std::remainder(x, y)), code(remquo(x, y, &q[0])), code(std::remquo(x, y, &q[1]))};
    for (int k = 0; k < 6; ++k) {
      ++answers;
      if (is[k] == (k < 2 ? cut : nearest) && (k < 4 || q[k - 4] == quotient)) continue;
      ++refused;
      if (argc == 2)
        std::fprintf(stderr, "%s(%016llX, %016llX) is %016llX, quotient %d, not %016llX, %d (%s)\n", k < 2 ? "fmod" : k < 4 ? "remainder" : "remquo", v, w, is[k], k < 4 ? quotient : q[k - 4], k < 2 ? cut : nearest,
                     quotient, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
