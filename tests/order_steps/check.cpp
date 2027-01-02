// SPDX-License-Identifier: Apache-2.0
// order_steps POINTS [wrong]    jnf and ynf of small numbers against a GB10's answers where these stop being NaN, 0 or -infinity: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

using Device = emu::device_math::Device<emu::fast_math::kFtz>;
static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "order_steps POINTS [wrong]\n"), 2;
  int read, n, answers = 0, refused = 0;
  unsigned w, want[8];
  while ((read = std::fscanf(f, "%d %x %x %x %x %x %x %x %x %x", &n, &w, &want[0], &want[1], &want[2], &want[3], &want[4], &want[5], &want[6], &want[7])) == 10) {
    const float x = number(w);
    const float is[] = {jnf(n, x), jn(n, x), Device::jn<13050>(n, x), ynf(n, x), yn(n, x), Device::yn<13050>(n, x)};  // two names, which are those of CUDA 13.0, and the function of 13.5
    for (int k = 0; k < 6; ++k) {
      const unsigned right = want[k / 3 * 4 + k % 3 / 2 * 2 + emu::fast_math::kFtz] ^ unsigned(argc == 3);
      ++answers;
      if (code(is[k]) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%d, %08X) of CUDA %s is %08X, not %08X\n", k < 3 ? "jnf" : "ynf", n, w, k % 3 == 2 ? "13.5" : "13.0", code(is[k]), right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
