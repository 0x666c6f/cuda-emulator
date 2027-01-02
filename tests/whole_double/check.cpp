// SPDX-License-Identifier: Apache-2.0
// whole_double NUMBERS [wrong]    trunc, floor, ceil, rint, nearbyint, round, lrint, llrint, lround and llround of a double against a GB10's answers for zeros, subnormal numbers, whole numbers, halves and their neighbors, infinities and NaNs: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include "device_math.h"

typedef unsigned long long U;
static_assert(std::is_same<decltype(nearbyint(1.0)), double>::value && std::is_same<decltype(std::round(1)), double>::value && std::is_same<decltype(rint(1.0f)), float>::value, "the overloads");
static_assert(std::is_same<decltype(lrint(1.0)), long>::value && std::is_same<decltype(std::llround(1.0)), long long>::value, "to integers");
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "whole_double NUMBERS [wrong]\n"), 2;
  const char* const names[] = {"trunc", "floor", "ceil", "rint", "round", "lrint", "lround", "nearbyint", "llrint", "llround"};
  const int column[] = {0, 1, 2, 3, 4, 5, 6, 3, 5, 6};  // of the seven in NUMBERS
  int answers = 0, refused = 0;
  U w, want[7];
  char mark[8];
  while (std::fscanf(f, "%llx", &w) == 1) {
    for (U& v : want)
      if (std::fscanf(f, "%llx", &v) != 1) return std::fprintf(stderr, "a line ends early\n"), 2;
    if (std::fscanf(f, "%7s", mark) != 1) return std::fprintf(stderr, "a line ends early\n"), 2;
    const double x = number(w);
    const U is[10][2] = {{code(trunc(x)), code(std::trunc(x))}, {code(floor(x)), code(std::floor(x))}, {code(ceil(x)), code(std::ceil(x))}, {code(rint(x)), code(std::rint(x))},
                         {code(round(x)), code(std::round(x))}, {U(lrint(x)), U(std::lrint(x))}, {U(lround(x)), U(std::lround(x))}, {code(nearbyint(x)), code(std::nearbyint(x))},
                         {U(llrint(x)), U(std::llrint(x))}, {U(llround(x)), U(std::llround(x))}};
    for (int k = 0; k < 10; ++k) {
      const U right = want[column[k]] ^ U(argc == 3);
      for (const U r : is[k]) {
        ++answers;
        if (r == right) continue;
        ++refused;
        if (argc == 2) std::fprintf(stderr, "%s(%016llX) is %016llX, not %016llX (%s)\n", names[k], w, r, right, mark);
      }
    }
  }
  if (!std::feof(f)) return std::fprintf(stderr, "a line is no number\n"), 2;
  std::fclose(f);
  std::printf("%d of %d refused\n", refused, answers);
}
