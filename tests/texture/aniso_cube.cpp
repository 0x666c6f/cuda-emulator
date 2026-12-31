// The gradient reads of cubemaps of aniso_cube.cu by the rule of a GB10, with faults. The emulator's own reads are in aniso_cube.cu.   aniso_cube [FAULT [LINE]]
//
// The rule: the driver reads at at, at + dx and at + dy, which are places on faces. On different faces, there is one sample. On the same face, it is a
// plane, with the row of samples of a plane. Over an edge the samples stay on the face, or go on over the next one with a seamless filter.
#include "aniso_sum.h"

#include <stdio.h>
#include <stdlib.h>
#include <string>
namespace fixture {
#include "aniso_cube.h"
}
// Faults that move samples come after those of the blend.
enum CubeFault { ALWAYS_A_ROW = BLEND_FAULTS, FIRST_ROW_ONLY, CORNER_LOST, FULL_WEIGHT, CUBE_FAULTS };

/* The texel at x, y of a face, or `past` its edge: the next face lies flat beside it. over_edge has the first row only. */
static FaceTexel unfolded(int face, int32_t x, int32_t y, int32_t n, int fault) {
  const int32_t past = std::max({-1 - x, x - n, -1 - y, y - n, 0});
  const auto to = [n](int32_t v) { return std::min(std::max(v, -1), n); };
  FaceTexel at = over_edge(face, to(x), to(y), n);
  if (!past || fault == FIRST_ROW_ONLY) return at;
  // The same texel as a direction from the middle of the cube, `past` rows further from the edge to the first face.
  const FaceTexel edge = at;
  for (const int side : {0, 1})
    for (const int way : {-1, 1}) {
      FaceTexel in = edge;
      (side ? in.y : in.x) += way;
      const bool leaves = in.x < 0 || in.x >= n || in.y < 0 || in.y >= n;
      if (!leaves) continue;
      const FaceTexel back = over_edge(edge.face, in.x, in.y, n);
      if (back.face == face) (side ? at.y : at.x) -= way * past;
    }
  return at;
}
/* One sample at a place that may be over edges, with a seamless filter. In a corner, where both coordinates are over an edge, there is no texel. A
 * sample that has one there is first moved back until it is beside the corner; the weight at the end of a side is then 255/256. The missing
 * weight goes to the other three in equal parts, and what is left over to the opposite texel. A NaN or an infinity in one of these three shows, whatever
 * its weight is. */
static Tap tap_over_edges(int level, Place x, Place y, int face, uint32_t whole, uint32_t unit, int32_t n, int fault) {
  const auto out = [n](int64_t v) { return v < 0 || v >= n; };
  if ((out(x.i) || out(x.i + 1)) && (out(y.i) || out(y.i + 1)))
    for (Place* const p : {&x, &y}) {
      if (p->i < -1) *p = {-1, 0};
      if (p->i >= n) *p = {n - 1, fault == FULL_WEIGHT ? 256u : 255u};
    }
  uint32_t w[4];
  share(whole, x.k, y.k, w);
  Tap tap = {level, {}, {}, {}, {}, {}};
  int missing = -1;
  for (int i = 0; i < 4; i++) {
    const int64_t a = x.i + (i & 1), b = y.i + (i >> 1);
    if (out(a) && out(b)) {
      missing = i;
      continue;
    }
    const FaceTexel at = unfolded(face, int32_t(a), int32_t(b), n, fault);
    tap.x[i] = at.x, tap.y[i] = at.y, tap.face[i] = at.face, tap.weight[i] = w[i] * unit, tap.there[i] = whole && (!(i & 1) || x.k) && (!(i >> 1) || y.k);
  }
  if (missing >= 0 && fault != CORNER_LOST) {
    const uint32_t beside = (w[missing] + 1) / 3;
    for (int i = 0; i < 4; i++)
      if (i != missing) tap.weight[i] += (i == 3 - missing ? w[missing] - 2 * beside : beside) * unit, tap.there[i] = whole > 0;
  }
  return tap;
}
static std::vector<Tap> cube_taps(const fixture::CubeShape& s, const fixture::CubeRead& q, unsigned limit, int way, int fault) {
  TextureRead r;
  r.shape = Shape::Cube;
  for (int i = 0; i < 3; i++) r.at[i] = q.at[i], r.dx[i] = q.dx[i], r.dy[i] = q.dy[i];
  Level first = {};
  first.width = first.height = uint32_t(s.side), first.depth = 6;
  float at[3][3];
  three_places(r, at);
  const OnCube from = on_cube(at[0]), one = on_cube(at[1]), two = on_cube(at[2]);
  const bool linear = way & 1, between = way & 2, seamless = way & 4, plane = fault == ALWAYS_A_ROW || (one.face == from.face && two.face == from.face);
  int32_t ratio = 0, level;
  Direction to = {};
  if (plane) {
    const auto move = [&](const OnCube& c) { return Vector{{scaled10(move24(c.s, from.s) / 2, first.width), scaled10(move24(c.t, from.t) / 2, first.width), 0}}; };
    const Vector a = move(one), b = move(two);
    const int32_t length = level_of(a, b), width = length == kNoLevel ? kNoLevel : level_of_width(a, b, length);
    ratio = std::min(length - std::max(width, 0), limit_level(limit)), level = level_of_many(a, b, limit), to = direction_of(a, b, RIGHT);
  } else {
    level = level_on_cube(first, r);
  }
  cudaTextureDesc d = {};
  d.maxAnisotropy = limit, d.mipmapFilterMode = between ? cudaFilterModeLinear : cudaFilterModePoint;
  level = std::min(std::max(biased(d, level), 0), (s.levels - 1) * 256);
  const uint32_t next = between ? level & 255 : 0;
  std::vector<Tap> taps;
  for (int i = 0; i < (next ? 2 : 1); i++) {
    const int l = (between ? level >> 8 : (level + 128) >> 8) + i;
    const Row row = i ? row_of(plane ? ratio + int32_t(next) - 256 : 0, to, next, 0, RIGHT) : row_of(ratio, to, 256 - next, next, RIGHT);
    const uint32_t n = uint32_t(fixture::extent(s.side, l));
    const int fraction = 21; // for sides up to 8,192, and none here is longer
    for (size_t k = 0; k < row.at.size(); k++) {
      Place on[2];
      for (int axis = 0; axis < 2; axis++) {
        const double v = std::min(std::max(double(axis ? from.t : from.s), -16.0), 16.0);
        const int64_t middle = (int64_t(floor(ldexp(v, fraction - 1))) + (int64_t(1) << (fraction - 1))) * n;
        on[axis] = place_of(middle + int64_t(row.at[k][axis]) * (int64_t(1) << (fraction - 7)), fraction, linear);
      }
      if (linear && seamless) {
        taps.push_back(tap_over_edges(l, on[0], on[1], from.face, row.weight[k], row.unit, int32_t(n), fault));
        continue;
      }
      const Axis x = axis_of(on[0], n, cudaAddressModeClamp), y = axis_of(on[1], n, cudaAddressModeClamp);
      uint32_t w[4];
      share(row.weight[k], x.weight, y.weight, w);
      Tap tap = {l, {}, {}, {}, {}, {}};
      for (int j = 0; j < 4; j++)
        tap.x[j] = x.at[j & 1], tap.y[j] = y.at[j >> 1], tap.face[j] = from.face, tap.weight[j] = w[j] * row.unit, tap.there[j] = row.weight[k] && (!(j & 1) || x.weight) && (!(j >> 1) || y.weight);
      taps.push_back(tap);
    }
  }
  return taps;
}
int main(int argc, char** argv) {
  const int fault = argc > 1 ? atoi(argv[1]) : BLENDED, only = argc > 2 ? atoi(argv[2]) : -1;
  if (fault < 0 || fault >= CUBE_FAULTS || fault == ADDRESSES_SWAPPED || fault == NEXT_FIRST || fault == IN_TURNS) return 9;
  const int begin = argc == 5 ? atoi(argv[3]) : 0;
  const int end = argc == 5 ? atoi(argv[4]) : fixture::FORMATS;
  if ((argc != 5 && argc > 3) || begin < 0 || begin >= end || end > fixture::FORMATS) return 9;
  constexpr int rows = fixture::kCubeCount * fixture::kCubeWays * (sizeof fixture::kCubeLimits / sizeof *fixture::kCubeLimits);
  std::vector<std::string> lines((end - begin) * rows);
  std::vector<float> selected;
  int row = 0;
    for (int shape = 0; shape < fixture::kCubeCount; shape++) {
      const fixture::CubeShape& s = fixture::kCubes[shape];
      const std::vector<fixture::CubeRead> all = fixture::cube_reads(shape);
      for (int way = 0; way < fixture::kCubeWays; way++)
        for (const unsigned limit : fixture::kCubeLimits) {
          std::vector<std::vector<Tap>> prepared(fixture::kCubeReads);
          std::vector<float> places;
          for (int i = 0; i < fixture::kCubeReads; i++) {
            prepared[i] = cube_taps(s, all[i], limit, way, fault);
            for (const Tap& tap : prepared[i])
              for (int k = 0; k < 4; k++) places.insert(places.end(), {float(tap.level), float(tap.face[k]), float(tap.x[k]), float(tap.y[k]), float(tap.weight[k])});
          }
          const auto place_digest = fixture::digest(places);
          for (int format = begin; format < end; format++) {
            const int number = format * rows + row;
            std::vector<float> values(fixture::kCubeReads * 4);
            for (int i = 0; i < fixture::kCubeReads; i++) {
              const std::vector<Tap> taps = prepared[i];
              std::vector<Texels> texels(taps.size());
              for (int c = 0; c < 4; c++) {
                for (size_t t = 0; t < taps.size(); t++)
                  for (int k = 0; k < 4; k++) {
                    int level = taps[t].level, face = taps[t].face[k];
                    if (fault == WRONG_LEVEL) level = taps[0].level + (level == taps[0].level);
                    if (fault == WRONG_FACE) face ^= 1; // the opposite one
                    texels[t].raw[k] = fixture::raw_texel(format, level, taps[t].x[k], taps[t].y[k], (s.layers ? all[i].layer * 6 : 0) + face, c);
                  }
                values[4 * i + c] = bits<float>(blended(format, c, taps, texels, fault));
              }
            }
            char line[256];
            std::snprintf(line, sizeof line, "%d %s/%s/%s/%s/%s/%u %016llx %016llx\n", number, fixture::kFormats[format], s.name, way & 1 ? "linear" : "point", way & 2 ? "linear" : "point", way & 4 ? "seamless" : "apart", limit, fixture::digest(values), place_digest);
            lines[number - begin * rows] = line;
            if (number == only) selected = values;
          }
          row++;
        }
    }
  for (size_t i = 0; i < lines.size(); i++) {
    if (i + begin * rows == size_t(only))
      for (size_t j = 0; j < selected.size(); j++)
        printf("%08x%c", bits<uint32_t>(selected[j]), j % 4 == 3 ? '\n' : ' ');
    fputs(lines[i].c_str(), stdout);
  }
  return 0;
}
