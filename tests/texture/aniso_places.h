/* Where the samples of a gradient read are, and their weights, by the rule of a GB10. aniso_samples.cpp replays it with textures that show
 * the weights, and aniso_blend.cpp with texels of any value. */
#pragma once
#include <array>

#include "aniso_rule.h"
namespace fixture {
#include "aniso_samples.h"
}
enum SampleFault { RIGHT, HALF_TEXEL, WRONG_AXIS, EVEN_WEIGHTS, FINE_WEIGHTS, COUNT_BY_CEIL, APART_BY_FOOTPRINT, NO_DIRECTION, MIRRORED, APART_ON_AXIS, EXACT_DIRECTION, ONLY_DERIVATIVES, FINE_LENGTHS, SAMPLE_FAULTS };

struct Samples {
  int count;
  int32_t first[2], apart[2]; // the place of the first one from the middle, and the distance of the next, in 1/128 of a texel
  uint32_t inner, outer;  // the weights, in 1/1024
  uint32_t unit;          // of the parts of a weight that the texels of a sample get
};
/* 2^(-part/256) of 256, rounded: part is 0 to 255. */
static int32_t power_down(int32_t part) { return int32_t(floor(exp2(-part / 256.0) * 256 + 0.5)); }
/* The direction of the row: a texel, in 1/64 on each axis. It is that of the longest of the two derivatives and of 11/16 of their sum and
 * difference. The larger part of that has four digits and the smaller one the same step; both are taken in the middle of their step. */
struct Direction {
  int32_t at[2];
};
static Direction direction_of(const Vector& a, const Vector& b, int fault) {
  const auto parts = [](const Vector& v, const Vector& w, int sign) { // 11/16 of v + w or v - w
    Vector of = {};
    for (int i = 0; i < 2; i++) {
      const double sum = sum10(v.at[i], sign * w.at[i]);
      of.at[i] = sum > 0 ? copysign(cut10(round_to(sum * 11 / 16, unit(sum, 10))), v.at[i] + sign * w.at[i]) : 0;
    }
    return of;
  };
  // The lengths are compared in ten digits. If two are alike, the first counts of: a, the sum, b, the difference.
  const auto cut = [&](double v) { return fault == FINE_LENGTHS ? v : cut10(v); };
  const double la = cut(length10(a)), lb = cut(length10(b)), sum = cut(both10(a, b, 1)), difference = cut(both10(a, b, -1));
  const double most10 = std::max({la, lb, sum, difference});
  Vector longest = lb > la ? b : a;
  if (fault != ONLY_DERIVATIVES) {
    if (la == most10) longest = a;
    else if (sum == most10) longest = parts(a, b, 1);
    else if (lb == most10) longest = b;
    else longest = lb >= la ? parts(b, a, -1) : parts(a, b, -1); // the longer one less the shorter, or b less a
  }
  const int large = fabs(longest.at[1]) > fabs(longest.at[0]);
  const double most = fabs(longest.at[large]), least = fabs(longest.at[1 - large]);
  Direction to = {};
  if (!(most > 0)) return to;
  const double step = unit(most, 3);
  double x = floor(most / step) + 0.5, y = least >= step / 4 ? floor(least / step) + 0.5 : 0;
  if (fault == EXACT_DIRECTION) x = most, y = least;
  const double one = fault == APART_ON_AXIS ? x : sqrt(x * x + y * y);
  to.at[large] = int32_t(copysign(floor(x / one * 64 + 0.5), longest.at[large]));
  to.at[1 - large] = int32_t(copysign(floor(y / one * 64 + 0.5), longest.at[1 - large]));
  if (fault == MIRRORED) to.at[1] = -to.at[1];
  if (fault == WRONG_AXIS) std::swap(to.at[0], to.at[1]);
  return to;
}
static Samples samples_of(int32_t ratio, const Direction& to, int fault) {
  const uint32_t digit = fault != FINE_WEIGHTS; // the unit is the eighth digit of the inner weight, and not under 1/1024
  Samples s = {1, {0, 0}, {0, 0}, 1024, 1024, digit ? 4u : 1u};
  if (ratio <= 0) return s;
  if (ratio <= 256) { // two halves, 1 - 1/ratio texels from the middle, to the nearest 1/128. A half goes up: with the derivative, or against it
    const int32_t part = ratio == 256 ? 128 : power_down(ratio);
    s.count = 2, s.inner = s.outer = 512, s.unit = digit ? 2 : 1;
    for (int i = 0; i < 2; i++) {
      const int32_t along = fault == NO_DIRECTION ? abs(to.at[i]) : to.at[i], away = fault == APART_BY_FOOTPRINT ? along : (along * (256 - part) + 64) >> 7;
      s.first[i] = -away, s.apart[i] = 2 * away;
    }
  } else { // 1/ratio each, one texel apart: as many as it takes. The outer two share the rest
    const uint32_t inner = uint32_t(power_down(ratio & 255)) * 4 >> (ratio >> 8);
    for (s.count = 4; s.count * inner < 1024;) s.count += 2;
    if (fault == COUNT_BY_CEIL) s.count = 2 * int(ceil(exp2(ratio / 256.0) / 2));
    for (int i = 0; i < 2; i++) s.first[i] = -to.at[i] * (s.count - 1), s.apart[i] = 2 * to.at[i];
    s.inner = inner, s.outer = (1024 - (s.count - 2) * inner) / 2, s.unit = digit && inner > 256 ? 2 : 1;
    if (fault == EVEN_WEIGHTS) s.inner = s.outer = 1024 / s.count;
  }
  if (fault == HALF_TEXEL)
    for (int i = 0; i < 2; i++) s.first[i] += to.at[i];
  return s;
}
/* The four texels of one sample, and their weights in 1/1024: left and right of the upper row, then of the lower one. */
struct Tap {
  int level;
  int32_t x[4], y[4];
  uint32_t weight[4];
  bool there[4]; // a weight of zero may be a rounded one
  int32_t face[4] = {0, 0, 0, 0}; // of a cube
};
/* The samples of one level: where they are from the middle, in 1/128 of a texel, and the weight of each in units. */
struct Row {
  uint32_t unit;
  std::vector<std::array<int32_t, 2>> at;
  std::vector<uint32_t> weight;
};
/* The row of a level that has `share` of 256 of the read. `beyond`, in 1/256, is how far the level of the read is past this one: the footprint
 * is that much longer in its texels, and so are the steps, to 1/64. A next level has a row of its own, for the footprint in its larger texels. */
static Row row_of(int32_t ratio, const Direction& to, uint32_t share, uint32_t beyond, int fault) {
  const int32_t stretch = int32_t(floor(exp2(beyond / 256.0) * 64 + 0.25));
  Direction longer = to;
  for (int32_t& part : longer.at) part = part * stretch >> 6;
  Samples s = samples_of(ratio, longer, fault);
  if (s.count == 2 && ratio < 256) { // the distance of the two is stretched after it is rounded
    s = samples_of(ratio, to, fault);
    for (int i = 0; i < 2; i++) {
      const int32_t away = -s.first[i] * stretch >> 6;
      if (fault == RIGHT) s.first[i] = -away, s.apart[i] = 2 * away;
    }
  }
  Row row = {s.unit, {}, std::vector<uint32_t>(s.count)};
  for (int n = 0; n < s.count; n++) row.at.push_back({s.first[0] + n * s.apart[0], s.first[1] + n * s.apart[1]});
  const uint32_t all = 1024 / s.unit * share >> 8, inner = s.inner / s.unit;
  if (s.count == 1) row.weight[0] = all;
  else if (share == 256)
    for (int n = 0; n < s.count; n++) row.weight[n] = (n == 0 || n == s.count - 1 ? s.outer : s.inner) / s.unit;
  else // From the middle outward the sums are rounded, a tie down in the first half and up in the second. The outer ones have the rest of a half.
    for (int half = 0; half < 2; half++) {
      const int middle = s.count / 2 - 1 + half, way = half ? 1 : -1;
      uint32_t sum = 0;
      for (int k = 0; k < s.count / 2 - 1; k++) {
        const uint32_t next = ((k + 1) * inner * share + 127 + half) >> 8;
        row.weight[middle + way * k] = next - sum, sum = next;
      }
      row.weight[half ? s.count - 1 : 0] = all / 2 - sum;
    }
  return row;
}
/* All samples of a read, with a linear filter between levels if `between`: first those of the level before, then those of the next one. */
[[maybe_unused]] static std::vector<Tap> taps_of(const fixture::Shape& s, const fixture::Read& r, unsigned limit, bool linear, const std::array<cudaTextureAddressMode, 2>& mode, int fault, bool between = false) {
  const bool line = s.form == fixture::LINE;
  const uint32_t w = s.w, h = s.h ? s.h : 1;
  const Vector a = {{scaled10(r.dx[0], w), line ? 0 : scaled10(r.dx[1], h), 0}}, b = {{scaled10(r.dy[0], w), line ? 0 : scaled10(r.dy[1], h), 0}};
  const int32_t length = level_of(a, b), width = length == kNoLevel ? kNoLevel : level_of_width(a, b, length);
  const int32_t ratio = std::min(length - std::max(width, 0), limit_level(limit));
  int32_t at = level_of_many(a, b, limit);
  if (between) {
    cudaTextureDesc d = {};
    d.maxAnisotropy = limit, d.mipmapFilterMode = cudaFilterModeLinear;
    at = biased(d, at);
  }
  at = std::min(std::max(at, 0), (s.levels - 1) * 256);
  const Direction to = direction_of(a, b, fault);
  const uint32_t next = between ? at & 255 : 0;
  std::vector<Tap> taps;
  for (int i = 0; i < (next ? 2 : 1); i++) {
    const int level = (between ? at >> 8 : (at + 128) >> 8) + i;
    const Row row = i ? row_of(ratio + int32_t(next) - 256, to, next, 0, fault) : row_of(ratio, to, 256 - next, next, fault);
    for (size_t n = 0; n < row.at.size(); n++) {
      Axis on[2];
      for (int axis = 0; axis < 2; axis++) {
        const uint32_t side = fixture::extent(axis ? s.h : s.w, level);
        const int fraction = 21; // for sides up to 8,192, and none here is longer
        double from = axis && line ? 0 : r.at[axis];
        if (mode[axis] == cudaAddressModeWrap || mode[axis] == cudaAddressModeMirror) from = fmod(from, 2.0);
        int64_t place = int64_t(floor(ldexp(from, fraction))) * side;
        place += int64_t(row.at[n][axis]) * (int64_t(1) << (fraction - 7));
        on[axis] = axis_of(place_of(place, fraction, linear), side, mode[axis]);
      }
      // The weight goes to the two columns, and from each to the two rows. A tie goes
      // to the right column; then to the upper row in the left column, and to the lower one in the right column.
      const uint32_t whole = row.weight[n], right = (whole * on[0].weight + 128) >> 8;
      Tap tap = {level, {}, {}, {}, {}, {}};
      for (int k = 0; k < 4; k++) {
        const int x = k & 1, y = k >> 1;
        const uint32_t column = x ? right : whole - right, below = (column * on[1].weight + 127 + x) >> 8;
        tap.x[k] = on[0].at[x], tap.y[k] = on[1].at[y], tap.weight[k] = (y ? below : column - below) * row.unit;
        tap.there[k] = whole && (!x || on[0].weight) && (!y || on[1].weight);
      }
      taps.push_back(tap);
    }
  }
  return taps;
}
