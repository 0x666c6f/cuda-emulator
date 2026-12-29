// SPDX-License-Identifier: Apache-2.0
// norm_edges VECTORS exact    normf and rnormf against a GB10's answers where rnormf goes over to infinity: see README.md
// norm_edges VECTORS wrong    a control: each expected word with its last bit turned. Every one has to be refused
// norm_edges VECTORS early    a control: rnormf infinite for one word more. Each answer that this changes has to be refused, and there have to be some
// norm_edges VECTORS late     a control: rnormf infinite for one word less, the same
#include <cstdio>
#include <cstring>
#include "device_math.h"

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }
static unsigned code(float v) { unsigned w; std::memcpy(&w, &v, 4); return w; }
constexpr bool kFtz = emu::fast_math::kFtz;
constexpr unsigned kInfinity = 0x7F800000;
// The last length with an infinite answer, and the largest finite answer. With -ftz=true a component below 2^-126 is 0, so there the largest component decides.
constexpr unsigned kLast = kFtz ? 0x007FFFFF : 0x00200000, kFinite = kFtz ? 0x7E800000 : 0x7F7FFFFF;

int main(int argc, char** argv) {
  const char* const kModes[] = {"exact", "wrong", "early", "late"};
  int mode = 0;
  while (mode < 4 && (argc != 3 || std::strcmp(argv[2], kModes[mode]))) ++mode;
  std::FILE* const f = mode < 4 ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "norm_edges VECTORS exact|wrong|early|late\n"), 2;
  constexpr int kMost = 64;
  unsigned want[4], word;
  float p[kMost];
  int dim, vectors = 0, changed = 0, refused = 0, infinite = 0, read;
  while ((read = std::fscanf(f, "%x %x %x %x %d", &want[0], &want[1], &want[2], &want[3], &dim)) == 5) {
    if (dim < 1 || dim > kMost) return std::fprintf(stderr, "a vector of %d\n", dim), 2;
    unsigned largest = 0;
    for (int k = 0; k < dim; ++k) {
      if (std::fscanf(f, "%x", &word) != 1) return std::fprintf(stderr, "a vector ends early\n"), 2;
      p[k] = number(word);
      if ((word & 0x7FFFFFFFu) > largest) largest = word & 0x7FFFFFFFu;
    }
    ++vectors;
    unsigned is[2] = {code(normf(dim, p)), code(rnormf(dim, p))};
    const unsigned place = kFtz ? largest : is[0], before = is[1];
    if (mode == 2 && place <= kLast + 1) is[1] = kInfinity;
    if (mode == 3 && place >= kLast && is[1] == kInfinity) is[1] = kFinite;
    changed += is[1] != before;
    infinite += want[2 * kFtz + 1] == kInfinity;
    for (int k = 0; k < 2; ++k) {
      const unsigned right = want[2 * kFtz + k] ^ unsigned(mode == 1);
      if (is[k] == right) continue;
      ++refused;
      if (!mode) std::printf("%s of line %d is %08X, not %08X\n", k ? "rnormf" : "normf", vectors, is[k], right);
    }
  }
  std::fclose(f);
  const int due = mode == 0 ? 0 : mode == 1 ? 2 * vectors : changed;
  std::printf("%s: %d vectors, %d infinite and %d finite, %d words refused of %d\n", kModes[mode], vectors, infinite, vectors - infinite, refused, due);
  if (read != EOF || vectors < 42 || !infinite || infinite == vectors) return std::puts("vectors are missing"), 1;
  return refused != due || (mode && !due);
}
