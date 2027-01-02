// SPDX-License-Identifier: Apache-2.0
// yn_large_order POINTS MOST    ynf of CUDA 13.0 and that of 13.5 for orders up to MOST, against a GB10's answers: see README.md.
// It prints the number of answers that are not the expected ones, of all, and how many would be with the last bit of each expected word turned.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 3 ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "yn_large_order POINTS MOST\n"), 2;
  int read, n, answers = 0, refused = 0, turned = 0;
  unsigned x, want;
  while ((read = std::fscanf(f, "%d %x %x", &n, &x, &want)) == 3) {
    if (n > std::atoi(argv[2])) continue;
    const float is[] = {ynf(n, number(x)), yn(n, number(x)), emu::device_math::Device<emu::fast_math::kFtz>::yn<13050>(n, number(x))};
    for (int k = 0; k < 3; ++k) {
      ++answers, turned += code(is[k]) != (want ^ 1u);
      if (code(is[k]) == want) continue;
      ++refused;
      std::fprintf(stderr, "ynf(%d, %08X) of CUDA %s is %08X, not %08X\n", n, x, k == 2 ? "13.5" : "13.0", code(is[k]), want);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused, %d with words made wrong\n", refused, answers, turned);
}
