// SPDX-License-Identifier: Apache-2.0
// ilogb_edges NUMBERS [wrong]    ilogbf and its overloads against a GB10's answers for zeros, subnormal numbers, powers of two and their neighbors, infinities and NaNs: see README.md. wrong: each expected number with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "ilogb_edges NUMBERS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x;
  int want[2];
  while ((read = std::fscanf(f, "%x %d %d", &x, &want[0], &want[1])) == 3) {
    const int is[] = {ilogbf(number(x)), ilogb(number(x)), std::ilogb(number(x))};
    const int right = want[emu::fast_math::kFtz] ^ int(argc == 3);
    for (const int r : is) {
      ++answers;
      if (r == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "ilogbf(%08X) is %d, not %d\n", x, r, right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
