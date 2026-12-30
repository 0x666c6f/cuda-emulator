// Both programs need -ffp-contract=off for the host: a compiler that joins a product and a sum gives other reads.
// The reads of aniso_samples.cu and of its replay on the CPU, aniso_samples.cpp: gradients along the axes of a texture, where the
// derivatives in x and in y each have one part that is not zero, or none; and with ANISO_DIAGONAL, gradients at any angle. The textures show which texels a read takes, and with what weights.
#pragma once
#include <math.h>

#include <vector>

#ifndef ANISO_SEED
#define ANISO_SEED 4242u // aniso_samples.txt has the reads of this one
#endif

struct Read {
  float at[2], dx[2], dy[2];
};
enum Form { LINE, PLANE, PLANES }; // tex1DGrad, tex2DGrad, tex2DLayeredGrad
struct Shape {
  const char* name;
  int form, w, h, d, levels;
};
#ifdef ANISO_EDGES // reads over the edges of planes, also between two levels
#define ANISO_LEVELS
#endif
#ifdef ANISO_LEVELS // for reads between two levels: only mipmaps, and longer derivatives
#if defined(ANISO_DIAGONAL) || defined(ANISO_EDGES)
const Shape kShapes[] = {{"2dmip", PLANE, 320, 160, 0, 5}, {"2dlayeredmip", PLANES, 224, 168, 2, 4}};
constexpr int kShapeCount = 2;
#else
const Shape kShapes[] = {{"1dmip", LINE, 1280, 0, 0, 6}, {"2dmip", PLANE, 320, 160, 0, 5}, {"2dlayeredmip", PLANES, 224, 168, 2, 4}};
constexpr int kShapeCount = 3;
#endif
#elif defined(ANISO_DIAGONAL)
const Shape kShapes[] = {{"2d", PLANE, 80, 60, 0, 1}, {"2dodd", PLANE, 117, 43, 0, 1}, {"2dmip", PLANE, 320, 160, 0, 5}, {"2dlayered", PLANES, 80, 40, 2, 1}};
constexpr int kShapeCount = 4;
#else
const Shape kShapes[] = {{"1d", LINE, 640, 0, 0, 1}, {"1dmip", LINE, 1280, 0, 0, 6}, {"2d", PLANE, 80, 60, 0, 1}, {"2dodd", PLANE, 117, 43, 0, 1},
                         {"2dmip", PLANE, 320, 160, 0, 5}, {"2dlayered", PLANES, 80, 40, 2, 1}};
constexpr int kShapeCount = 6;
#endif
const unsigned kLimits[] = {2, 3, 4, 6, 7, 8, 10, 12, 15, 16, 0xFFFFFFFFu};
constexpr int kLimitCount = 11, kReads = 512;
// A texel of texture t, channel c is 1 if its column (t < 5), its row (t < 10) or their sum is 4 t + c, counted in twenties, and else 0. So
// the numbers of a read are the weights of its columns, of its rows, and of the stripes across them, which tell a row of samples from its
// mirror image. The last are only needed at an angle.
#ifdef ANISO_DIAGONAL
constexpr int kTextures = 15;
#else
constexpr int kTextures = 10;
#endif
constexpr int kPeriod = 20, kNumbers = 4 * kTextures;
inline float texel(int texture, int channel, int x, int y) {
  const int of = texture < 5 ? x : texture < 10 ? y : x + y;
  return of % kPeriod == texture % 5 * 4 + channel ? 1.0f : 0.0f;
}
struct Draws {
  unsigned state;
  unsigned next() { return state = state * 1664525u + 1013904223u, state >> 8; }
  float part() { return (float)next() / 16777216.0f; }
};
inline std::vector<Read> reads(int shape) {
  const Shape& s = kShapes[shape];
  const float side[2] = {(float)s.w, (float)(s.h ? s.h : 1)};
  Draws draws = {ANISO_SEED + (unsigned)shape};
  std::vector<Read> all;
#ifdef ANISO_DIAGONAL
  // A length at any angle, and across it a width: none, at right angles, or leaning.
  for (int i = 0; i < kReads; i++) {
    Read r = Read();
    for (int a = 0; a < 2; a++) r.at[a] = i % 4 ? draws.part() : (float)(draws.next() % 512) / 512;
    float along[2] = {2 * draws.part() - 1, 0};
    along[1] = sqrtf(1 - along[0] * along[0]);
    if (i % 8 == 3) along[0] = 0.75f, along[1] = 0.75f; // the diagonal itself
    if (draws.next() & 1) along[1] = -along[1];
    float length = 1.0f, width = 0.1f;
    length *= (float)(1 << draws.next() % 5);
    length *= 1 + draws.part();
    width *= (float)(1 << draws.next() % 6);
    width *= 1 + draws.part();
    float lean = 2 * draws.part() - 1;
    const unsigned kind = draws.next();
    if (kind & 6) lean = 0;
#ifdef ANISO_LEANING
    lean = lean < 0 ? lean - 0.5f : lean + 0.5f, width = length * (0.5f + 0.5f * draws.part()); // where the sum or the difference is the longest
#endif
    if (!(kind & 0x70)) width = 0;
    float* const first = kind & 1 ? r.dx : r.dy;
    float* const second = kind & 1 ? r.dy : r.dx;
    for (int a = 0; a < 2; a++) {
      const float across = a ? along[0] : -along[1];
      first[a] = along[a] * length;
      second[a] = across * width;
      second[a] += along[a] * lean * width;
    }
    for (int a = 0; a < 2; a++) r.dx[a] /= side[a], r.dy[a] /= side[a];
    all.push_back(r);
  }
#else
  for (int i = 0; i < kReads; i++) {
    Read r = Read();
    for (int a = 0; a < 2; a++) r.at[a] = i % 4 ? draws.part() : (float)(draws.next() % 512) / 512; // anywhere, and at simple places
    float length = 0.4f, width = 0.1f;
    length *= (float)(1 << draws.next() % 6);
    length *= 1 + draws.part();
    width *= (float)(1 << draws.next() % 7);
    width *= 1 + draws.part();
    if (i % 8 == 1) length = (float)(1 + draws.next() % 20), width = 1; // whole ratios
    const unsigned kind = draws.next();
    const int along = s.form != LINE && kind & 1; // the axis of the length
    float* const first = kind & 2 ? r.dx : r.dy;
    float* const second = kind & 2 ? r.dy : r.dx;
    first[along] = kind & 4 ? length : -length;
    if (kind >> 5 & 7) second[s.form == LINE || !(kind >> 8 & 7) ? along : 1 - along] = kind & 8 ? width : -width; // else, there is none
    for (int a = 0; a < 2; a++) r.dx[a] /= side[a], r.dy[a] /= side[a];
    all.push_back(r);
  }
#endif
#ifdef ANISO_LEVELS
  for (size_t i = 0; i < all.size(); i++)
    for (int a = 0; a < 2; a++) all[i].dx[a] *= 2.5f, all[i].dy[a] *= 2.5f;
#endif
#ifdef ANISO_EDGES
  // Of 8 reads, 6 are near an edge, 2 of these near a corner, and 1 is anywhere from -2 to 3, some of it on whole and half numbers.
  for (size_t i = 0; i < all.size(); i++) {
    const unsigned kind = draws.next();
    const float away[2] = {draws.part(), draws.part()};
    for (int a = 0; a < 2; a++) {
      const bool near = i % 8 < 2 || (i % 8 < 6 && (int)(i % 2) == a);
      if (near) all[i].at[a] = (float)(kind >> a & 1u) + (away[a] - 0.5f) * 32 / side[a];
      if (!near && i % 8 == 6) all[i].at[a] = away[a] * 5 - 2;
      if (i % 64 == 14) all[i].at[a] = (float)(int)(away[a] * 11) / 2 - 2;
    }
  }
#endif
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
