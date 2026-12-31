// SPDX-License-Identifier: Apache-2.0
// fast_steps POINTS [wrong]    __expf, __exp10f, __sinf, __tanf and __sincosf against a GB10's answers where the kind of the answer changes: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "fast_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }
static float first(float x) { float s, c; __sincosf(x, &s, &c); return s; }

struct Function {
  const char* name;
  float (*ways[2])(float);
};
static const Function functions[] = {{"__expf", {[](float x) { return __expf(x); }}}, {"__exp10f", {[](float x) { return __exp10f(x); }}},
                                     {"__sinf", {[](float x) { return __sinf(x); }, first}}, {"__tanf", {[](float x) { return __tanf(x); }}}};

int main(int argc, char** argv) {
  std::FILE* const file = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!file) return std::fprintf(stderr, "fast_steps POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want[2];
  char name[16], mark[8];
  while ((read = std::fscanf(file, "%15s %x %x %x %7s", name, &x, &want[0], &want[1], mark)) == 5) {
    const Function* f = nullptr;
    for (const Function& g : functions)
      if (!std::strcmp(g.name, name)) f = &g;
    if (!f) return std::fprintf(stderr, "%s is not known\n", name), 2;
    const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
    for (auto* const way : f->ways) {
      if (!way) continue;
      const unsigned is = code(way(number(x)));
      ++answers;
      if (is == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%08X) is %08X, not %08X\n", name, x, is, right);
    }
  }
  std::fclose(file);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
