// SPDX-License-Identifier: Apache-2.0
// pow_edges PAIRS          powf and __powf against a GB10's answers for the pairs beside their switches: see README.md
// pow_edges PAIRS wrong    the control: each expected word with its last bit turned, all of which have to be refused
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "device_math.h"
#include "fast_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }
int main(int argc, char** argv) {
  const bool control = argc == 3 && !std::strcmp(argv[2], "wrong");
  std::FILE* const f = argc == 2 || control ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "pow_edges PAIRS [wrong]\n"), 2;
  char name[8];
  unsigned x, y, want[2];
  int pairs[2] = {}, refused = 0, read;
  while ((read = std::fscanf(f, "%7s %x %x %x %x", name, &x, &y, &want[0], &want[1])) == 5) {
    const bool fast = !std::strcmp(name, "__powf");
    if (!fast && std::strcmp(name, "powf")) return std::fprintf(stderr, "no function %s\n", name), 2;
    const unsigned is = code(fast ? __powf(number(x), number(y)) : powf(number(x), number(y)));
    const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(control);
    ++pairs[fast];
    if (is == right) continue;
    ++refused;
    if (!control) std::printf("%s(%08X, %08X) is %08X, not %08X\n", name, x, y, is, right);
  }
  std::fclose(f);
  std::printf("%d pairs of powf and %d of __powf, %d %s\n", pairs[0], pairs[1], refused, control ? "of the wrong words refused" : "wrong");
  if (read != EOF || pairs[0] < 24 || pairs[1] < 22) return std::puts("pairs are missing"), 1;
  return control ? refused != pairs[0] + pairs[1] : refused != 0;
}
