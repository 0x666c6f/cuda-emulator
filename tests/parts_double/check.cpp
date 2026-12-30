// SPDX-License-Identifier: Apache-2.0
// parts_double NUMBERS [modf|whole|frexp|exponent]    modf and frexp of a double against a GB10's answers for zeros, subnormal numbers, both sides of 1, 2^52 and 2^63, infinities and NaNs: see README.md. With a name that expected result has its last bit turned
// It prints the number of answers of which one of the two results is not the expected one, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"

typedef unsigned long long U;
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  const char* const names[] = {"frexp", "exponent", "modf", "whole"};
  bool turned[4] = {};
  if (argc == 3) for (int k = 0; k < 4; ++k) turned[k] = !std::strcmp(argv[2], names[k]);
  std::FILE* const f = argc == 2 || turned[0] || turned[1] || turned[2] || turned[3] ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "parts_double NUMBERS [modf|whole|frexp|exponent]\n"), 2;
  int read, answers = 0, refused = 0, power;
  U w, half, fraction, whole;
  char mark[8];
  while ((read = std::fscanf(f, "%llx %llx %d %llx %llx %7s", &w, &half, &power, &fraction, &whole, mark)) == 6) {
    half ^= U(turned[0]), power ^= int(turned[1]), fraction ^= U(turned[2]), whole ^= U(turned[3]);
    const double x = number(w);
    double n[] = {0.25, 0.25};  // no answer has it, nor -9999, so a result that is not written is noticed
    int e[] = {-9999, -9999};
    const double part[] = {modf(x, &n[0]), std::modf(x, &n[1])}, split[] = {frexp(x, &e[0]), std::frexp(x, &e[1])};
    for (int k = 0; k < 2; ++k) {
      answers += 2;
      if (code(part[k]) != fraction || code(n[k]) != whole) {
        ++refused;
        if (argc == 2) std::fprintf(stderr, "modf(%016llX) is %016llX and %016llX, not %016llX and %016llX (%s)\n", w, code(part[k]), code(n[k]), fraction, whole, mark);
      }
      if (code(split[k]) != half || e[k] != power) {
        ++refused;
        if (argc == 2) std::fprintf(stderr, "frexp(%016llX) is %016llX and %d, not %016llX and %d (%s)\n", w, code(split[k]), e[k], half, power, mark);
      }
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
