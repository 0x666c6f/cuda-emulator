// SPDX-License-Identifier: Apache-2.0
// gamma_poles POINTS [wrong]    tgammaf and lgammaf at negative whole numbers and beside them, against a GB10's answers: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "gamma_poles POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want[4];
  char mark[8];
  while ((read = std::fscanf(f, "%x %x %x %x %x %7s", &x, &want[0], &want[1], &want[2], &want[3], mark)) == 6) {
    const float a = number(x), is[] = {tgammaf(a), tgamma(a), std::tgamma(a), lgammaf(a), lgamma(a), std::lgamma(a)};
    for (int k = 0; k < 6; ++k) {
      const unsigned right = want[k / 3 * 2 + emu::fast_math::kFtz] ^ unsigned(argc == 3);
      ++answers;
      if (code(is[k]) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%08X) is %08X, not %08X\n", k < 3 ? "tgammaf" : "lgammaf", x, code(is[k]), right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
