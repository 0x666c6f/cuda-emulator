// SPDX-License-Identifier: Apache-2.0
// modf_edges NUMBERS [fraction|whole]    modff and its overloads against a GB10's fractions and whole numbers for zeros, subnormal numbers, whole numbers and their neighbors, infinities and NaNs: see README.md. fraction, whole: that expected word with its last bit turned
// It prints the number of answers of which one of the two words is not the expected one, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  const bool fraction = argc == 3 && !std::strcmp(argv[2], "fraction"), whole = argc == 3 && !std::strcmp(argv[2], "whole");
  std::FILE* const f = argc == 2 || fraction || whole ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "modf_edges NUMBERS [fraction|whole]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, part[2], full[2];
  char mark[8];
  while ((read = std::fscanf(f, "%x %x %x %x %x %7s", &x, &part[0], &full[0], &part[1], &full[1], mark)) == 6) {
    float n[] = {0.25f, 0.25f, 0.25f};  // no answer has it, so a whole number that is not written is noticed
    const float is[] = {modff(number(x), &n[0]), modf(number(x), &n[1]), std::modf(number(x), &n[2])};
    const unsigned a = part[emu::fast_math::kFtz] ^ unsigned(fraction), b = full[emu::fast_math::kFtz] ^ unsigned(whole);
    for (int k = 0; k < 3; ++k) {
      ++answers;
      if (code(is[k]) == a && code(n[k]) == b) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "modff(%08X) is %08X and %08X, not %08X and %08X (%s)\n", x, code(is[k]), code(n[k]), a, b, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
