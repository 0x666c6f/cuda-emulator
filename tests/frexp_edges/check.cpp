// SPDX-License-Identifier: Apache-2.0
// frexp_edges NUMBERS [wrong]    frexpf and its overloads against a GB10's fractions and exponents for zeros, subnormal numbers, powers of two and their neighbors, infinities and NaNs: see README.md. wrong: each expected exponent one larger
// It prints the number of answers whose fraction or exponent is not the expected one, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "frexp_edges NUMBERS [wrong]\n"), 2;
  int read, answers = 0, refused = 0, power[2];
  unsigned x, part[2];
  char mark[8];
  while ((read = std::fscanf(f, "%x %x %d %x %d %7s", &x, &part[0], &power[0], &part[1], &power[1], mark)) == 6) {
    int n[] = {-9999, -9999, -9999};  // no answer has it, so an exponent that is not written is noticed
    const float is[] = {frexpf(number(x), &n[0]), frexp(number(x), &n[1]), std::frexp(number(x), &n[2])};
    const unsigned right = part[emu::fast_math::kFtz];
    const int due = power[emu::fast_math::kFtz] + (argc == 3);
    for (int k = 0; k < 3; ++k) {
      ++answers;
      if (code(is[k]) == right && n[k] == due) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "frexpf(%08X) is %08X and %d, not %08X and %d (%s)\n", x, code(is[k]), n[k], right, due, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
