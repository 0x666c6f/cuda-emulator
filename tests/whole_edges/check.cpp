// SPDX-License-Identifier: Apache-2.0
// whole_edges NUMBERS [wrong]    truncf, floorf, ceilf, rintf, nearbyintf and roundf and their overloads against a GB10's answers for zeros, subnormal numbers, whole numbers, halves and their neighbors, infinities and NaNs: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "whole_edges NUMBERS [wrong]\n"), 2;
  const char* const names[] = {"truncf", "floorf", "ceilf", "rintf", "roundf", "nearbyintf"};
  int answers = 0, refused = 0;
  unsigned w, want[2][5];
  char mark[8];
  while (std::fscanf(f, "%x", &w) == 1) {
    for (auto& mode : want)
      for (unsigned& v : mode)
        if (std::fscanf(f, "%x", &v) != 1) return std::fprintf(stderr, "a line ends early\n"), 2;
    if (std::fscanf(f, "%7s", mark) != 1) return std::fprintf(stderr, "a line ends early\n"), 2;
    const float x = number(w);
    const float is[6][3] = {{truncf(x), trunc(x), std::trunc(x)}, {floorf(x), floor(x), std::floor(x)}, {ceilf(x), ceil(x), std::ceil(x)},
                            {rintf(x), rint(x), std::rint(x)}, {roundf(x), round(x), std::round(x)}, {nearbyintf(x), nearbyint(x), std::nearbyint(x)}};
    for (int k = 0; k < 6; ++k) {
      const unsigned right = want[emu::fast_math::kFtz][k < 5 ? k : 3] ^ unsigned(argc == 3);  // nearbyintf is rintf
      for (const float r : is[k]) {
        ++answers;
        if (code(r) == right) continue;
        ++refused;
        if (argc == 2) std::fprintf(stderr, "%s(%08X) is %08X, not %08X (%s)\n", names[k], w, code(r), right, mark);
      }
    }
  }
  if (!std::feof(f)) return std::fprintf(stderr, "a line is no number\n"), 2;
  std::fclose(f);
  std::printf("%d of %d refused\n", refused, answers);
}
