// SPDX-License-Identifier: Apache-2.0
// bessel_overflow POINTS [wrong]    cyl_bessel_i0f, cyl_bessel_i1f and y1f against a GB10's answers beside the first infinity: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "device_math.h"

using Device = emu::device_math::Device<emu::fast_math::kFtz>;
static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }

struct Function {
  const char* name;
  float (*ways[3])(float);  // two names, which are those of CUDA 13.0, and the function of 13.5
};
static const Function functions[] = {
    {"cyl_bessel_i0f", {[](float x) { return cyl_bessel_i0f(x); }, [](float x) { return cyl_bessel_i0(x); }, [](float x) { return Device::cyl_bessel_i0<13050>(x); }}},
    {"cyl_bessel_i1f", {[](float x) { return cyl_bessel_i1f(x); }, [](float x) { return cyl_bessel_i1(x); }, [](float x) { return Device::cyl_bessel_i1<13050>(x); }}},
    {"y1f", {[](float x) { return y1f(x); }, [](float x) { return y1(x); }, [](float x) { return Device::y1<13050>(x); }}}};

int main(int argc, char** argv) {
  std::FILE* const file = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!file) return std::fprintf(stderr, "bessel_overflow POINTS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  unsigned x, want[4];
  char name[16], mark[8];
  while ((read = std::fscanf(file, "%15s %x %x %x %x %x %7s", name, &x, &want[0], &want[1], &want[2], &want[3], mark)) == 7) {
    const Function* f = nullptr;
    for (const Function& g : functions)
      if (!std::strcmp(g.name, name)) f = &g;
    if (!f) return std::fprintf(stderr, "%s is not known\n", name), 2;
    for (int k = 0; k < 3; ++k) {
      const unsigned is = code(f->ways[k](number(x))), right = want[k / 2 * 2 + emu::fast_math::kFtz] ^ unsigned(argc == 3);
      ++answers;
      if (is == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s(%08X) of CUDA %s is %08X, not %08X\n", name, x, k == 2 ? "13.5" : "13.0", is, right);
    }
  }
  std::fclose(file);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
