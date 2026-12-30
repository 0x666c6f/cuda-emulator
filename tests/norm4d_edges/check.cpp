// SPDX-License-Identifier: Apache-2.0
// norm4d_edges VECTORS [wrong]    norm4df against a GB10's answers where it overflows, gets subnormal or loses a number: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "norm4d_edges VECTORS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, y, z, w, want[2];
  char mark[8];
  while ((read = std::fscanf(f, "%x %x %x %x %x %x %7s", &x, &y, &z, &w, &want[0], &want[1], mark)) == 7) {
    const float is[] = {norm4df(number(x), number(y), number(z), number(w))};
    const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
    for (const float r : is) {
      ++answers;
      if (code(r) == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "norm4df(%08X, %08X, %08X, %08X) is %08X, not %08X (%s)\n", x, y, z, w, code(r), right, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a vector ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
