// SPDX-License-Identifier: Apache-2.0
// fast_pow_whole POINTS [wrong]    __powf of whole numbers against a GB10's answers: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "fast_math.h"

static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "fast_pow_whole POINTS [wrong]\n"), 2;
  int read, x, y, answers = 0, refused = 0;
  unsigned want;
  while ((read = std::fscanf(f, "%d %d %x", &x, &y, &want)) == 3) {
    const unsigned is = code(__powf(float(x), float(y))), right = want ^ unsigned(argc == 3);
    ++answers;
    if (is == right) continue;
    ++refused;
    if (argc == 2) std::fprintf(stderr, "__powf(%d, %d) is %08X, not %08X\n", x, y, is, right);
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
