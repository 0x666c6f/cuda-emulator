// SPDX-License-Identifier: Apache-2.0
// log_split NUMBERS [wrong]    logf, log10f and their overloads against a GB10's answers beside 2/3 of a power of two: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "log_split NUMBERS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want[4];  // logf with subnormals kept and flushed, then log10f
  while ((read = std::fscanf(f, "%x %x %x %x %x", &x, &want[0], &want[1], &want[2], &want[3])) == 5) {
    const float v = number(x), is[] = {logf(v), log(v), std::log(v), log10f(v), log10(v), std::log10(v)};
    for (int i = 0; i < 6; ++i) {
      const unsigned right = want[i / 3 * 2 + emu::fast_math::kFtz] ^ unsigned(argc == 3);
      ++answers;
      if (code(is[i]) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%08X) is %08X, not %08X\n", i < 3 ? "logf" : "log10f", x, code(is[i]), right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
