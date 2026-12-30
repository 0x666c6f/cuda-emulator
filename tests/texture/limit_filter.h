// Filtered reads at the longest sides of a GB10: what limit_filter.cu asks the device for, and limit_filter.cpp works out on the host.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifndef LIMIT_SEED
#define LIMIT_SEED 31337u
#endif

namespace limit_filter {
enum Kind { LINE, LINES, PLANE, PITCH, LEVELS, VOLUME };
/* One long side of `most` texels at the longest, and 2 on the others. */
struct Shape {
  const char* name;
  Kind kind;
  int axis, most;
};
constexpr Shape kShapes[] = {{"1d", LINE, 0, 131072},       {"1dlayered", LINES, 0, 32768},  {"2dx", PLANE, 0, 131072},   {"2dy", PLANE, 1, 65536},   {"2dpitchx", PITCH, 0, 131072},
                             {"2dpitchy", PITCH, 1, 65000}, {"2dmipmapx", LEVELS, 0, 32768}, {"2dmipmapy", LEVELS, 1, 32768}, {"3dx", VOLUME, 0, 16384}, {"3dz", VOLUME, 2, 32768}};
constexpr int kShapeCount = sizeof kShapes / sizeof kShapes[0];
/* The last sides that are taken, and the first one that is not. */
constexpr int kBelow[] = {3, 1, 0, -1};

enum Mode { WRAP, CLAMP, MIRROR, BORDER }; // as in CUDA
struct Way {
  const char* name;
  bool normalized;
  Mode mode;
};
constexpr Way kWays[] = {{"texels/clamp", false, CLAMP}, {"texels/border", false, BORDER}, {"unit/clamp", true, CLAMP}, {"unit/border", true, BORDER}, {"unit/wrap", true, WRAP}, {"unit/mirror", true, MIRROR}};
constexpr int kReads = 1024;

/* Two numbers, which name a texel between them: no two are alike. Both are whole and below 2^12, so that a blend with weights in 1/256 is exact in FP32. */
struct Two {
  float low, high;
};
inline Two texel(int along, int a, int b) { return {float((uint32_t(along) * 1597u + 1) & 4095u), float((along >> 12) * 4 + a * 2 + b + 1)}; }

struct Read {
  float at;
  int a, b; // the texel on the short sides, read in its middle
};
/* First the ends of the side, its middle, and the powers of two where a rule may change, each at five places of a texel. Then anywhere from a quarter before to
 * a quarter behind: at an edge between two weights, or a few steps of the float beside it. */
inline std::vector<Read> reads(int n, const Way& way) {
  const int near[] = {-2, -1, 0, 1, 8191, 8192, 16383, 16384, 32767, 32768, 65535, 65536, n / 2, n - 2, n - 1, n, n + 1};
  const double part[] = {0, 0.25, 0.5, 0.75, 255.0 / 256};
  constexpr int kFirst = 17 * 5;
  std::vector<Read> all;
  uint32_t state = LIMIT_SEED;
  const auto draw = [&](uint32_t k) { return state = state * 1664525u + 1013904223u, (state >> 8) % k; };
  for (int i = 0; i < kReads; i++) {
    double texels;
    int steps = 0;
    if (i < kFirst) {
      texels = near[i / 5] + part[i % 5];
    } else {
      const int whole = int(draw(uint32_t(n + n / 2))) - n / 4, weight = int(draw(256));
      texels = whole + (weight + 0.5) / 256;
      steps = int(draw(7)) - 3;
    }
    Read r;
    r.at = float(way.normalized ? texels / n : texels);
    for (; steps; steps += steps < 0 ? 1 : -1) r.at = nextafterf(r.at, steps < 0 ? -INFINITY : INFINITY);
    r.a = int(draw(2));
    r.b = int(draw(2));
    all.push_back(r);
  }
  return all;
}
/* --case SHAPE/SIZE: that texture alone. --words FILE: the two numbers of each read too, line after line. Both may follow the other arguments. */
struct Options {
  const char* one = nullptr;
  FILE* words = nullptr;
  int plain = 0; // how many arguments are before them
  Options(int argc, char** argv) {
    while (plain + 1 < argc && strncmp(argv[plain + 1], "--", 2)) plain++;
    for (int i = plain + 1; i < argc; i += 2) {
      if (i + 1 < argc && !strcmp(argv[i], "--case")) one = argv[i + 1];
      else if (i + 1 < argc && !strcmp(argv[i], "--words") && (words = fopen(argv[i + 1], "wb"))) continue;
      else fprintf(stderr, "%s: not understood\n", argv[i]), exit(9);
    }
  }
  bool skips(const Shape& s, int n) const {
    char name[64];
    snprintf(name, sizeof name, "%s/%d", s.name, n);
    return one && strcmp(name, one);
  }
  void write(const std::vector<Two>& values) const {
    if (words && (fwrite(values.data(), sizeof(Two), values.size(), words) != values.size() || fflush(words))) exit(9);
  }
};
inline uint64_t digest(const std::vector<Two>& values) {
  uint64_t d = 14695981039346656037ull;
  for (const Two& v : values)
    for (const float f : {v.low, v.high}) {
      union { float f; uint32_t u; } bits = {f};
      for (int i = 0; i < 4; i++) d = (d ^ (bits.u >> 8 * i & 255)) * 1099511628211ull;
    }
  return d;
}
} // namespace limit_filter
