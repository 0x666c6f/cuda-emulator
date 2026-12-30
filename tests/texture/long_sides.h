// Which textures long_sides.cu makes and reads, for the program on a GB10 and for the reference on the host.
#pragma once
#include <math.h>
#include <stdint.h>

#include <set>
#include <vector>

#ifndef LONG_SEED
#define LONG_SEED 90210u
#endif

namespace long_sides {
enum Call { LINE, LINE_LOD, LINES, PLANE, PLANE_LOD, PLANES, VOLUME, NO_READ };
enum { ARRAY, MIPMAP, PITCH };
/* A texture with one long side and the others of 2 texels. A cubemap has no short side: it is only allocated and bound, with texels of a byte. */
struct Shape {
  const char* name;
  int axis; // of the long side
  int resource;
  unsigned flags; // 1 layered, 4 cubemap, 8 gather, as in CUDA
  Call call;
};
constexpr Shape kShapes[] = {
    {"1d/x", 0, ARRAY, 0, LINE},          {"1dmipmap/x", 0, MIPMAP, 0, LINE_LOD},   {"1dlayered/x", 0, ARRAY, 1, LINES},    {"2d/x", 0, ARRAY, 0, PLANE},
    {"2d/y", 1, ARRAY, 0, PLANE},         {"2dmipmap/x", 0, MIPMAP, 0, PLANE_LOD},  {"2dmipmap/y", 1, MIPMAP, 0, PLANE_LOD}, {"2dgather/x", 0, ARRAY, 8, PLANE},
    {"2dgather/y", 1, ARRAY, 8, PLANE},   {"2dlayered/x", 0, ARRAY, 1, PLANES},     {"2dlayered/y", 1, ARRAY, 1, PLANES},   {"3d/x", 0, ARRAY, 0, VOLUME},
    {"3d/y", 1, ARRAY, 0, VOLUME},        {"3d/z", 2, ARRAY, 0, VOLUME},            {"2dpitch/x", 0, PITCH, 0, PLANE},      {"2dpitch/y", 1, PITCH, 0, PLANE},
    {"cube", 0, ARRAY, 4, NO_READ},       {"cubelayered", 0, ARRAY, 5, NO_READ}};
constexpr int kShapeCount = sizeof kShapes / sizeof kShapes[0];
/* The longest side of each shape, as cudaGetDeviceProperties of a GB10 names it. One texel more is refused: by the array, or for pitched memory by the object. */
constexpr int kLimits[kShapeCount] = {131072, 32768, 32768, 131072, 65536, 32768, 32768, 32768, 32768, 32768, 32768, 16384, 16384, 32768, 131072, 65000, 32768, 32768};

/* The extents that cudaMalloc3DArray takes. */
inline void extent_of(const Shape& s, int n, int e[3]) {
  if (s.call == NO_READ) { e[0] = e[1] = n, e[2] = 6; return; }
  const bool line = s.call == LINE || s.call == LINE_LOD || s.call == LINES;
  e[0] = 2, e[1] = line ? 0 : 2, e[2] = s.call == LINES || s.call == PLANES || s.call == VOLUME ? 2 : 0;
  e[s.axis] = n;
}
/* Around 16,384, at the longest side, and beyond it. A side that is a power of two does not show how many digits a coordinate keeps, so there are others
 * too. A cubemap at its limit would take gigabytes: only the size beyond it is tried, which must not be made. */
inline std::set<int> sizes_of(const Shape& s, int most) {
  std::set<int> sizes = {16383, 16384, 16385, most + 1};
  if (s.call != NO_READ)
    for (const int n : {20011, 50021, 65537, 100003, most - 1, most})
      if (n <= most) sizes.insert(n);
  return sizes;
}
/* Each texel has a number of its own, and none is 0, the color of the border. */
inline uint32_t texel(int along, int a, int b) { return uint32_t(along + 1) | uint32_t(a) << 24 | uint32_t(b) << 25; }

enum Mode { WRAP, CLAMP, MIRROR, BORDER };
struct Way {
  const char* name;
  bool normalized;
  Mode mode;
};
constexpr Way kWays[] = {{"texels/clamp", false, CLAMP}, {"texels/border", false, BORDER}, {"unit/clamp", true, CLAMP}, {"unit/border", true, BORDER}, {"unit/wrap", true, WRAP}, {"unit/mirror", true, MIRROR}};
constexpr int kWayCount = 6, kReads = 1024;
struct Read {
  float at;
  int a, b; // on the short sides
};
/* The first 64 are at the ends, in the middle and around 8,192 and 16,384. The others are anywhere, half of them within a few steps of the edge between
 * two texels. */
inline std::vector<Read> reads(int n, const Way& way) {
  const int near[] = {-2, -1, 0, 1, 8191, 8192, 16382, 16383, 16384, 16385, 16386, n / 2, n - 2, n - 1, n, n + 1};
  std::vector<Read> all(kReads);
  uint32_t state = LONG_SEED;
  const auto draw = [&](uint32_t k) { return state = state * 1664525u + 1013904223u, (state >> 8) % k; };
  for (int i = 0; i < kReads; i++) {
    const int in = i < 64 ? near[i / 4] : int(draw(uint32_t(n) + n / 2)) - n / 4;
    const double part = i < 64 ? (i % 4) / 4.0 : i % 2 ? draw(256) / 256.0 : 0;
    float at = float(way.normalized ? (in + part) / n : in + part);
    if (i % 4 == 3 || (i >= 64 && part == 0))
      for (int k = int(draw(9)) - 4; k; k += k < 0 ? 1 : -1) at = nextafterf(at, k < 0 ? -INFINITY : INFINITY);
    all[i] = {at, int(draw(2)), int(draw(2))};
  }
  return all;
}
inline uint64_t digest(const std::vector<uint32_t>& values) {
  uint64_t d = 14695981039346656037ull;
  for (const uint32_t v : values)
    for (int i = 0; i < 4; i++) d = (d ^ (v >> 8 * i & 255)) * 1099511628211ull;
  return d;
}
} // namespace long_sides
