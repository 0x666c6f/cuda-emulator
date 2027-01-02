// SPDX-License-Identifier: Apache-2.0
// expm1_itself POINTS [wrong]    expm1f and its overloads, and that of CUDA 13.5, against a GB10's answers where they first are not the number itself: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "expm1_itself POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want[2];
  while ((read = std::fscanf(f, "%x %x %x", &x, &want[0], &want[1])) == 3) {
    const float is[] = {expm1f(number(x)), expm1(number(x)), std::expm1(number(x)), emu::device_math::Device<emu::fast_math::kFtz>::expm1<13050>(number(x))};
    for (int k = 0; k < 4; ++k) {
      const unsigned right = want[k == 3] ^ unsigned(argc == 3);
      ++answers;
      if (code(is[k]) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "expm1f(%08X) of CUDA %s is %08X, not %08X\n", x, k == 3 ? "13.5" : "13.0", code(is[k]), right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
