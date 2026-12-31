// SPDX-License-Identifier: Apache-2.0
// pairs_double PAIRS [wrong]    nextafter, copysign, fdim, fmax and fmin of doubles against a GB10's answers for zeros, both sides of 2^-1022, neighbors, infinities and NaNs: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include "device_math.h"

typedef unsigned long long U;
static_assert(std::is_same<decltype(nextafter(1.0, 1.0f)), double>::value && std::is_same<decltype(std::fmax(1, 1)), double>::value && std::is_same<decltype(fmax(1.0f, 1.0f)), float>::value, "the overloads");
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "pairs_double PAIRS [wrong]\n"), 2;
  const char* const names[] = {"nextafter", "copysign", "fdim", "fmax", "fmin"};
  int read, answers = 0, refused = 0;
  U v, w, want[5];
  char mark[8];
  while ((read = std::fscanf(f, "%llx %llx %llx %llx %llx %llx %llx %7s", &v, &w, &want[0], &want[1], &want[2], &want[3], &want[4], mark)) == 8) {
    const double x = number(v), y = number(w);
    const U is[5][2] = {{code(nextafter(x, y)), code(std::nextafter(x, y))}, {code(copysign(x, y)), code(std::copysign(x, y))}, {code(fdim(x, y)), code(std::fdim(x, y))},
                        {code(fmax(x, y)), code(std::fmax(x, y))}, {code(fmin(x, y)), code(std::fmin(x, y))}};
    for (int k = 0; k < 5; ++k)
      for (const U r : is[k]) {
        ++answers;
        if (r == (want[k] ^ U(argc == 3))) continue;
        ++refused;
        if (argc == 2) std::fprintf(stderr, "%s(%016llX, %016llX) is %016llX, not %016llX (%s)\n", names[k], v, w, r, want[k], mark);
      }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
