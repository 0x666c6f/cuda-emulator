// The footprints of aniso_level.cu and of its replay on the CPU, aniso_level.cpp: gradient reads that may take several samples, of textures
// whose mipmap levels are flat. Level l is 256 l everywhere, so whatever the samples are, a read gives the level it was made at, in 1/256.
#pragma once
#include <math.h>

#include <vector>

struct Footprint {
  float at[3], dx[3], dy[3];
};
enum Form { LINE, PLANE, PLANES, FACES, CUBES }; // tex1DGrad, tex2DGrad, tex2DLayeredGrad, texCubemapGrad, texCubemapLayeredGrad
struct Shape {
  const char* name;
  int form, w, h, d, levels;
};
const Shape kShapes[] = {{"1d", LINE, 1000, 0, 0, 10},      {"2d", PLANE, 64, 64, 0, 7},      {"2dodd", PLANE, 117, 37, 0, 7}, {"2dwide", PLANE, 2048, 3, 0, 12},
                         {"2dlayered", PLANES, 64, 48, 2, 7}, {"cube", FACES, 32, 32, 6, 6}, {"cubelayered", CUBES, 16, 16, 12, 5}};
constexpr int kShapeCount = 7;
struct Way { // how the level is used
  const char* name;
  int texels, between, plain; // the filters, disableTrilinearOptimization
  float bias, low, high;
};
const Way kWays[] = {{"plain", 1, 1, 1, 0, 0, 99}, {"steep", 1, 1, 0, 0, 0, 99}, {"point", 0, 0, 0, 0, 0, 99}, {"moved", 0, 1, 0, 1.37f, 0.6f, 4.3f}};
constexpr int kWayCount = 4;
const unsigned kLimits[] = {2, 3, 4, 6, 7, 8, 10, 12, 15, 16, 0xFFFFFFFFu};
constexpr int kLimitCount = 11, kReads = 768, kSpecial = 13;

struct Draws {
  unsigned state;
  unsigned next() { return state = state * 1664525u + 1013904223u, state >> 8; }
  float part() { return (float)next() / 16777216.0f; }
  float around() { return 2 * part() - 1; }
};
// A third each: any two derivatives; the axes of an ellipse, turned, whose ratio is near a limit; special values. In all, a drawn size.
inline std::vector<Footprint> footprints(int shape) {
  const Shape& s = kShapes[shape];
  const bool cube = s.form == FACES || s.form == CUBES;
  const float special[kSpecial] = {0, -0.0f, 1e-40f, -1e-38f, 1.17549435e-38f, 1e30f, -3e38f, NAN, INFINITY, -INFINITY, 1, -0.5f, 1.0f / 64};
  const float ratios[] = {1, 1.5f, 2, 3, 4, 6, 8, 10, 12, 16, 40};
  const float side[3] = {(float)s.w, (float)(s.h ? s.h : 1), (float)s.w};
  Draws draws = {99u + (unsigned)shape};
  std::vector<Footprint> all;
  for (int i = 0; i < kReads; i++) {
    Footprint f = Footprint();
    for (int a = 0; a < 3; a++) f.at[a] = cube ? draws.around() : draws.part();
    if (cube && i % 4) f.at[i / 4 % 3] = i & 1 ? 1.0f : -1.0f;
    float size = 1.0f;
    size *= (float)(1 << draws.next() % 7);
    size *= 0.5f + draws.part();
    const int kind = i % 3;
    if (kind == 1) {
      const float ratio = ratios[draws.next() % 11] * (1 + 0.02f * draws.around()), c = draws.around(), t = sqrtf(1 - c * c);
      const int k = cube ? i / 4 % 3 : 2, u = k == 0 ? 1 : 0, v = k == 2 ? 1 : 2; // within a face
      f.dx[u] = size * ratio * c / 4, f.dx[v] = size * ratio * t / 4, f.dy[u] = -size * t / 4, f.dy[v] = size * c / 4;
      if (i & 2)
        for (int a = 0; a < 3; a++) {
          const float x = f.dx[a];
          f.dx[a] = f.dy[a], f.dy[a] = x;
        }
    } else {
      for (int a = 0; a < 3; a++) {
        f.dx[a] = draws.around() * size, f.dy[a] = draws.around() * size;
        f.dy[a] *= (float)(1 << draws.next() % 4) / 4;
      }
    }
    for (int a = 0; a < 3; a++) f.dx[a] /= side[a], f.dy[a] /= side[a];
    if (kind == 2) {
      float* const parts[] = {&f.dx[0], &f.dx[1], &f.dx[2], &f.dy[0], &f.dy[1], &f.dy[2]};
      for (int n = 1 + (int)(draws.next() % 3); n > 0; n--) {
        const unsigned which = draws.next() % 6;
        *parts[which] = special[draws.next() % kSpecial];
      }
      if (i % 5 == 0)
        for (int a = 0; a < 3; a++) f.dy[a] = -2 * f.dx[a]; // no area
    }
    all.push_back(f);
  }
  return all;
}
inline int extent(int n, int level) { return n >> level ? n >> level : 1; }
inline unsigned long long digest(const std::vector<float>& v) {
  unsigned long long h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < v.size(); i++) {
    union {
      float f;
      unsigned u;
    } w;
    w.f = v[i];
    for (int b = 0; b < 32; b += 8) h = (h ^ (w.u >> b & 255u)) * 0x100000001B3ull;
  }
  return h;
}
