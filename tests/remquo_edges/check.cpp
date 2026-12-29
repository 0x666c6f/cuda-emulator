// SPDX-License-Identifier: Apache-2.0
// remquo_edges PAIRS [wrong]    remquof and its overloads against a GB10's answers: see README.md. wrong: each expected rest with its last bit turned
// It prints two counts of refused answers. Specified, what CUDA describes: the word of a rest, that a rest is NaN, and the sign and the low 3 bits of quo beside a number.
// The GPU's own, what it leaves open: that quo has no other bits, that a NaN is 7FFFFFFF, and that quo is 0 beside it.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }
struct Answer { bool nan; unsigned rest; int quo; };
static bool read(std::FILE* f, Answer& a) {
  char word[16];
  if (std::fscanf(f, "%15s", word) != 1) return false;
  a = {!std::strcmp(word, "NaN"), 0x7FFFFFFFu, 0};
  if (a.nan) return true;
  a.rest = unsigned(std::strtoul(word, nullptr, 16));
  return std::fscanf(f, "%d", &a.quo) == 1;
}

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "remquo_edges PAIRS [wrong]\n"), 2;
  int fields, numbers = 0, nans = 0, specified = 0, own = 0;
  unsigned x, y;
  while ((fields = std::fscanf(f, "%x %x", &x, &y)) == 2) {
    Answer want[2];
    if (!read(f, want[0]) || !read(f, want[1])) return std::fprintf(stderr, "a pair ends early\n"), 2;
    Answer right = want[emu::fast_math::kFtz];
    if (argc == 3) right.rest ^= 1u, right.nan = false;
    for (int name = 0; name < 3; ++name) {
      int quo = 12345;
      const float r = name == 0 ? remquof(number(x), number(y), &quo) : name == 1 ? remquo(number(x), number(y), &quo) : std::remquo(number(x), number(y), &quo);
      const int low = quo < 0 ? -(-quo & 7) : quo & 7;
      const bool said = right.nan ? r != r : code(r) == right.rest && low == right.quo;
      ++(want[emu::fast_math::kFtz].nan ? nans : numbers);
      specified += !said;
      own += said && (quo != right.quo || code(r) != right.rest);
      if (argc == 2 && (!said || quo != right.quo || code(r) != right.rest))
        std::fprintf(stderr, "%s: remquof(%08X, %08X) is %08X with quo %d, not %08X with %d\n", said ? "the GPU's own" : "specified", x, y, code(r), quo, right.rest, right.quo);
    }
  }
  std::fclose(f);
  if (fields != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d %d %d %d\n", numbers, nans, specified, own);
}
