// SPDX-License-Identifier: Apache-2.0
// tanf_half_pi NUMBERS [wrong]    __tanf against a GB10's answers beside multiples of pi/2: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "fast_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "tanf_half_pi NUMBERS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want;
  while ((read = std::fscanf(f, "%x %x", &x, &want)) == 2) {
    const unsigned is = code(__tanf(number(x)));
    ++answers;
    if (is == (want ^ unsigned(argc == 3))) continue;
    ++refused;
    if (argc == 2) std::fprintf(stderr, "__tanf(%08X) is %08X, not %08X\n", x, is, want);
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
