// SPDX-License-Identifier: Apache-2.0
// fmod_multiples PAIRS [wrong]    fmodf and its overloads against a GB10's answers for x of 2^23 * y and 2^24 * y: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "fmod_multiples PAIRS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, y, want[2];
  while ((read = std::fscanf(f, "%x %x %x %x %*s", &x, &y, &want[0], &want[1])) == 4) {
    const float a = number(x), b = number(y), is[] = {fmodf(a, b), fmod(a, b), std::fmod(a, b)};
    const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
    for (const float r : is) {
      ++answers;
      if (code(r) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "fmodf(%08X, %08X) is %08X, not %08X\n", x, y, code(r), right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
