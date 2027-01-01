// SPDX-License-Identifier: Apache-2.0
// sincospif_halves POINTS [wrong]    sincospif, sinpif and cospif and their overloads against a GB10's answers at whole, half and quarter numbers: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "sincospif_halves POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned w, want[4];
  while ((read = std::fscanf(f, "%x %x %x %x %x", &w, &want[0], &want[1], &want[2], &want[3])) == 5) {
    const float x = number(w);
    float s[4], c[4];
    sincospif(x, &s[0], &c[0]);
    sincospi(x, &s[1], &c[1]);
    s[2] = sinpif(x), s[3] = sinpi(x), c[2] = cospif(x), c[3] = cospi(x);
    for (int k = 0; k < 8; ++k) {
      const unsigned right = want[2 * emu::fast_math::kFtz + k / 4] ^ unsigned(argc == 3), is = code(k < 4 ? s[k] : c[k - 4]);
      ++answers;
      if (is == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "the %s of %s for %08X is %08X, not %08X\n", k < 4 ? "sine" : "cosine", k % 4 < 2 ? "sincospi" : "sinpi or cospi", w, is, right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
