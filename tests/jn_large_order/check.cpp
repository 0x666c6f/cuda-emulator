// SPDX-License-Identifier: Apache-2.0
// jn_large_order POINTS MOST    jnf of CUDA 13.0 and that of 13.5 for orders above 2,000 and up to MOST, against a GB10's answers: see README.md.
// It prints the number of answers that are not the expected ones, of all, and how many would be with the last bit of each expected word turned.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 3 ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "jn_large_order POINTS MOST\n"), 2;
  int read, n, answers = 0, refused = 0, turned = 0;
  unsigned x, want[2];
  while ((read = std::fscanf(f, "%d %x %x %x", &n, &x, &want[0], &want[1])) == 4) {
    if (n > std::atoi(argv[2])) continue;
    const float is[] = {jnf(n, number(x)), emu::device_math::Device<emu::fast_math::kFtz>::jn<13050>(n, number(x))};
    for (int k = 0; k < 2; ++k) {
      ++answers, turned += code(is[k]) != (want[k] ^ 1u);
      if (code(is[k]) == want[k]) continue;
      ++refused;
      std::fprintf(stderr, "jnf(%d, %08X) of CUDA %s is %08X, not %08X\n", n, x, k ? "13.5" : "13.0", code(is[k]), want[k]);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused, %d with words made wrong\n", refused, answers, turned);
}
