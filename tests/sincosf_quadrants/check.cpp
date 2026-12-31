// SPDX-License-Identifier: Apache-2.0
// sincosf_quadrants NUMBERS [wrong]    both results of __sincosf against a GB10's beside multiples of pi/2: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "fast_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "sincosf_quadrants NUMBERS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want[2];
  while ((read = std::fscanf(f, "%x %x %x", &x, &want[0], &want[1])) == 3) {
    float is[] = {number(0x12345678u), number(0x12345678u)};
    __sincosf(number(x), &is[0], &is[1]);
    for (int i = 0; i < 2; ++i) {
      ++answers;
      if (code(is[i]) == (want[i] ^ unsigned(argc == 3))) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "__sincosf(%08X) gives the %s %08X, not %08X\n", x, i ? "cosine" : "sine", code(is[i]), want[i]);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
