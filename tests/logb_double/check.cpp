// SPDX-License-Identifier: Apache-2.0
// logb_double NUMBERS [logb|ilogb]    logb and ilogb of a double, and their overloads, against a GB10's answers: see README.md. logb, ilogb: that expected answer with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
// logb_double all    prints the answers for each power of two that is not subnormal and its two neighbors, with both signs
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include "device_math.h"

typedef unsigned long long U;
static_assert(std::is_same<decltype(logb(1.0)), double>::value && std::is_same<decltype(std::logb(1)), double>::value && std::is_same<decltype(logb(1.0f)), float>::value, "logb");
static_assert(std::is_same<decltype(ilogb(1.0)), int>::value && std::is_same<decltype(std::ilogb(1)), int>::value && std::is_same<decltype(ilogb(1.0f)), int>::value, "ilogb");
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "all")) {
    for (U e = 1; e < 2047; ++e)
      for (U k = 0; k < 6; ++k) {
        const double x = number(((e << 52) + k / 2 - 1) | (k & 1) << 63);
        std::printf("%016llX %d\n", code(logb(x)), ilogb(x));
      }
    return 0;
  }
  const bool first = argc == 3 && !std::strcmp(argv[2], "logb"), second = argc == 3 && !std::strcmp(argv[2], "ilogb");
  std::FILE* const f = argc == 2 || first || second ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "logb_double NUMBERS [logb|ilogb] | all\n"), 2;
  int read, answers = 0, refused = 0, whole;
  U w, want;
  char mark[8];
  while ((read = std::fscanf(f, "%llx %llx %d %7s", &w, &want, &whole, mark)) == 4) {
    const double x = number(w), a[] = {logb(x), std::logb(x)};
    const int b[] = {ilogb(x), std::ilogb(x)};
    want ^= U(first), whole ^= int(second);
    for (int k = 0; k < 2; ++k) {
      ++answers;
      if (code(a[k]) == want && b[k] == whole) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "logb(%016llX) is %016llX, ilogb %d, not %016llX and %d (%s)\n", w, code(a[k]), b[k], want, whole, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
