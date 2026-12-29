// The gradient reads of cubemaps of aniso_cube.cu and of its replay on the CPU, aniso_cube.cpp. The texels are those of aniso_blend.h, with a value
// of their own on each face, level and layer.
#pragma once
#include <math.h>

#include <vector>

struct CubeRead {
  float at[3], dx[3], dy[3];
  int layer;
};
struct CubeShape {
  const char* name;
  int side, layers, levels;
};
const CubeShape kCubes[] = {{"cube", 32, 0, 6}, {"cubeodd", 21, 0, 4}, {"cubelayered", 24, 2, 5}};
constexpr int kCubeCount = 3, kCubeReads = 512;
const unsigned kCubeLimits[] = {2, 4, 6, 16};
constexpr int kCubeWays = 8; // 1: a filter between texels, 2: between levels, 4: seamless

struct CubeDraws {
  unsigned state;
  unsigned next(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
  float number(int e) { return ldexpf((float)((int)next(2097153) - 1048576), e - 20); } // -1 to 1 in 1/2^20, times 2^e: nothing is rounded
};
/* Of four reads one is anywhere on a face; one is near an edge and its derivatives stay on the face, so that only the row runs over the edge;
 * one is near an edge and its derivatives may go to the next face; and one has derivatives that also leave the plane of the face. */
inline std::vector<CubeRead> cube_reads(int shape) {
  CubeDraws draws = {ANISO_SEED + 100u * (unsigned)shape};
  std::vector<CubeRead> all(kCubeReads);
  for (int i = 0; i < kCubeReads; i++) {
    CubeRead& q = all[i];
    const int face = (int)draws.next(6), m = face / 2, a = (m + 1) % 3, b = (m + 2) % 3, kind = i % 4, axes[2] = {a, b};
    q.at[m] = face & 1 ? -1.0f : 1.0f;
    for (const int k : axes) q.at[k] = draws.number(0);
    if (kind == 1 || kind == 2) {
      const bool corner = draws.next(4) == 0;
      const int to = draws.next(2) ? a : b;
      for (const int k : axes) {
        const float in = fabsf(draws.number(-2 - (int)draws.next(3)));
        if (corner || k == to) q.at[k] = draws.next(2) ? 1 - in : in - 1;
      }
    }
    const int size = -(int)draws.next(5), thin = size - (int)draws.next(6);
    for (const int k : axes) q.dx[k] = draws.number(size), q.dy[k] = draws.number(thin);
    q.dx[m] = q.dy[m] = 0;
    if (kind == 3) q.dx[m] = draws.number(size - 1), q.dy[m] = draws.number(thin - 1);
    if (draws.next(4) == 0) q.dy[a] = q.dy[b] = 0;
    if (draws.next(5) == 0) q.dx[draws.next(2) ? a : b] = 0;
    if (kind == 1)
      for (const int k : axes) {
        if (fabsf(q.at[k] + q.dx[k]) >= 1) q.dx[k] = -q.dx[k];
        if (fabsf(q.at[k] + q.dy[k]) >= 1) q.dy[k] = -q.dy[k];
      }
    const bool turned = draws.next(2) != 0;
    const int scale = draws.next(4) ? 0 : (int)draws.next(9) - 4; // the length of a direction does not count
    for (int k = 0; k < 3; k++) {
      const float dx = ldexpf(q.dx[k], scale), dy = ldexpf(q.dy[k], scale);
      q.at[k] = ldexpf(q.at[k], scale), q.dx[k] = turned ? dy : dx, q.dy[k] = turned ? dx : dy;
    }
    q.layer = i / 4 % 2;
  }
  return all;
}
