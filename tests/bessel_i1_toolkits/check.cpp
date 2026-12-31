// SPDX-License-Identifier: Apache-2.0
// bessel_i1_toolkits POINTS [wrong]    cyl_bessel_i1f, its overload, and that of CUDA 13.5, against a GB10's answers where the two first and last differ: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "bessel_i1_toolkits POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want[2];
  char mark[8];
  while ((read = std::fscanf(f, "%x %x %x %7s", &x, &want[0], &want[1], mark)) == 4) {
    const float is[] = {cyl_bessel_i1f(number(x)), cyl_bessel_i1(number(x)), emu::device_math::Device<emu::fast_math::kFtz>::cyl_bessel_i1<13050>(number(x))};
    for (int k = 0; k < 3; ++k) {
      const unsigned right = want[k == 2] ^ unsigned(argc == 3);
      ++answers;
      if (code(is[k]) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "cyl_bessel_i1f(%08X) of CUDA %s is %08X, not %08X\n", x, k == 2 ? "13.5" : "13.0", code(is[k]), right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
