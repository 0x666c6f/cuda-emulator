// SPDX-License-Identifier: Apache-2.0
// fast_exp_whole POINTS [wrong]    __expf and __exp10f of whole numbers against a GB10's answers: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "fast_math.h"

static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "fast_exp_whole POINTS [wrong]\n"), 2;
  int read, x, answers = 0, refused = 0;
  unsigned want[2];
  char name[16];
  while ((read = std::fscanf(f, "%15s %d %x %x", name, &x, &want[0], &want[1])) == 4) {
    const bool ten = !std::strcmp(name, "__exp10f");
    if (!ten && std::strcmp(name, "__expf")) return std::fprintf(stderr, "%s is not known\n", name), 2;
    const unsigned is = code(ten ? __exp10f(float(x)) : __expf(float(x))), right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
    ++answers;
    if (is == right) continue;
    ++refused;
    if (argc == 2) std::fprintf(stderr, "%s(%d) is %08X, not %08X\n", name, x, is, right);
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
