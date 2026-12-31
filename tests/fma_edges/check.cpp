// SPDX-License-Identifier: Apache-2.0
// fma_edges SETS [wrong]    fmaf and its overloads against a GB10's answers for sets where one rounding differs from two, near cancellation, at the ends of the range, for infinities and NaNs: see README.md. wrong: each
// expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "fma_edges SETS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned at, x, y, z, want[2];
  char kind[24];
  while ((read = std::fscanf(f, "%x %x %x %x %x %x %23s", &at, &x, &y, &z, &want[0], &want[1], kind)) == 7) {
    const float a = number(x), b = number(y), c = number(z);
    const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
    for (const float r : {fmaf(a, b, c), fma(a, b, c), std::fma(a, b, c)}) {
      ++answers;
      if (code(r) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "fmaf(%08X, %08X, %08X) is %08X, not %08X (%s, set %08X)\n", x, y, z, code(r), right, kind, at);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
