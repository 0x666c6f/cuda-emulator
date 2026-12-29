// What limit_filter.cu gives on a GB10, worked out on the host. Nothing of the emulator is in here.   limit_filter [FAULT [LINE]] [--case SHAPE/SIZE] [--words FILE]
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>

#include "limit_filter.h"
using namespace limit_filter;
enum Fault { NONE, OLD_DIGITS, ALWAYS_23_DIGITS, WEIGHT_IS_CUT, NO_FILTER, NEXT_TEXEL, NEIGHBORS_SWAPPED, ONE_TEXEL_MORE, FAULTS };

/* The digits after the point that a coordinate from 0 to 1 keeps, on a side over 8,192: 22, and 23 on one over 16,384. Lines and planes without layers and
 * levels have the 23 only over 65,536. Before, the emulator had 22 on all of these. */
static int digits_of(const Shape& s, int n, int fault) {
  const bool plain = s.kind == LINE || s.kind == PLANE || s.kind == PITCH;
  if (fault == OLD_DIGITS) return 22;
  return fault == ALWAYS_23_DIGITS || n > (plain ? 65536 : 16384) ? 23 : 22;
}
/* The texel that a place on the side stands for, or -1 for the border, which is 0. */
static int64_t inside(int64_t i, int n, Mode mode) {
  switch (mode) {
    case BORDER: return i < 0 || i >= n ? -1 : i;
    case WRAP: return ((i % n) + n) % n;
    case MIRROR: i = ((i % (2 * n)) + 2 * n) % (2 * n); return i < n ? i : 2 * n - 1 - i;
    default: return std::min<int64_t>(std::max<int64_t>(i, 0), n - 1);
  }
}
static Two filtered(const Shape& s, int n, const Way& way, const Read& r, int fault) {
  // The place in texels, in units of 2^-digits. A coordinate in texels has eight digits and the rounding; more are not needed.
  const int digits = way.normalized ? digits_of(s, n, fault) : 20;
  const double cut = floor(ldexp(double(r.at), digits));
  const int64_t place = way.normalized ? int64_t(cut) * n : int64_t(cut);
  // Texel i has its middle at i + 1/2. The weight of the next one is rounded to 1/256, a tie up.
  const int64_t half = int64_t(1) << (digits - 1), round = fault == WEIGHT_IS_CUT ? 0 : half >> 8;
  const int64_t in256 = (place - half + round) >> (digits - 8);
  int64_t i = in256 >> 8, weight = in256 & 255;
  if (fault == NO_FILTER) i = place >> digits, weight = 0;
  if (fault == NEXT_TEXEL) i++;
  if (fault == NEIGHBORS_SWAPPED) weight = 256 - weight;
  const int a = s.kind == LINE || s.kind == LINES ? 0 : r.a, b = s.kind == LINES || s.kind == VOLUME ? r.b : 0;
  const auto at = [&](int64_t k) {
    const int64_t t = inside(k, n, way.mode);
    return t < 0 ? Two{0, 0} : texel(int(t), a, b);
  };
  const Two p = at(i), q = at(i + 1);
  return {(p.low * float(256 - weight) + q.low * float(weight)) / 256, (p.high * float(256 - weight) + q.high * float(weight)) / 256};
}
int main(int argc, char** argv) {
  const Options options(argc, argv);
  const int fault = options.plain > 0 ? atoi(argv[1]) : NONE, only = options.plain > 1 ? atoi(argv[2]) : -1;
  if (fault < 0 || fault >= FAULTS) return 9;
  int line = 0;
  for (const Shape& s : kShapes)
    for (const int below : kBelow) {
      const int n = s.most - below;
      if (options.skips(s, n)) continue;
      const bool taken = n <= s.most + (fault == ONE_TEXEL_MORE), made = taken || s.kind == PITCH; // memory is there, but no object takes it
      printf("%d make %s/%d error-%d\n", line++, s.name, n, made ? 0 : 1);
      if (!made) continue;
      printf("%d bind %s/%d error-%d\n", line++, s.name, n, taken ? 0 : 1);
      if (!taken || n > s.most) continue;
      for (const Way& way : kWays) {
        if (s.kind == LEVELS && !way.normalized) continue;
        const std::vector<Read> all = reads(n, way);
        std::vector<Two> values;
        for (const Read& r : all) values.push_back(filtered(s, n, way, r, fault));
        if (line == only)
          for (int i = 0; i < kReads; i++) printf("%a %d %d %a %a\n", all[i].at, all[i].a, all[i].b, values[i].low, values[i].high);
        options.write(values);
        printf("%d read %s/%d/%s %016llx\n", line++, s.name, n, way.name, (unsigned long long)digest(values));
      }
    }
  return 0;
}
