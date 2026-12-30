// What long_sides.cu gives on a GB10, by a rule of a few lines on the host. Nothing of the emulator is in here.   long_sides [FAULT]
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>

#include "long_sides.h"
using namespace long_sides;
enum Fault { NONE, NEXT_TEXEL, ENDS_AT_16384, SHORT_SIDES_SWAPPED, ALWAYS_22_DIGITS, ALWAYS_23_DIGITS, FAULTS };

/* The digits after the point that a coordinate from 0 to 1 keeps: 21, 22 if the side is over 8,192, and 23 if it is over 16,384. Lines and planes
 * without layers, levels and gather, which may be longer than all others, have the 23 only over 65,536. */
static int digits_of(const Shape& s, int n) {
  const bool plain = (s.call == LINE || s.call == PLANE) && !s.flags;
  return n <= 8192 ? 21 : n <= (plain ? 65536 : 16384) ? 22 : 23;
}
/* The texel on the long side, or -1 for the border. A texel is a floor: there is no filter. */
static int texel_at(double at, const Shape& s, int n, const Way& way, int fault) {
  int64_t i;
  if (way.normalized) {
    if (way.mode == WRAP || way.mode == MIRROR) at = fmod(at, 2);
    const int digits = fault == ALWAYS_22_DIGITS ? 22 : fault == ALWAYS_23_DIGITS ? 23 : digits_of(s, n);
    i = int64_t(floor(ldexp(at, digits))) * n >> digits;
  } else {
    i = int64_t(floor(at));
  }
  if (fault == NEXT_TEXEL) i++;
  if (way.mode == BORDER) return i < 0 || i >= n ? -1 : int(fault == ENDS_AT_16384 ? std::min<int64_t>(i, 16383) : i);
  if (way.mode == WRAP) i = (i % n + n) % n;
  if (way.mode == MIRROR) i = (i % (2 * n) + 2 * n) % (2 * n), i = i < n ? i : 2 * n - 1 - i;
  return int(std::min<int64_t>(std::max<int64_t>(i, 0), (fault == ENDS_AT_16384 ? std::min(n, 16384) : n) - 1));
}
int main(int argc, char** argv) {
  const int fault = argc > 1 ? atoi(argv[1]) : NONE;
  if (fault < 0 || fault >= FAULTS) return 9;
  int line = 0;
  for (int k = 0; k < kShapeCount; k++) {
    const Shape& s = kShapes[k];
    printf("%d limit %s %d\n", line++, s.name, kLimits[k]);
    for (const int n : sizes_of(s, kLimits[k])) {
      const bool fits = n <= kLimits[k], made = fits || s.resource == PITCH;
      printf("%d make %s/%d %s-error-%d\n", line++, s.name, n, s.resource == ARRAY ? "array" : s.resource == MIPMAP ? "mipmap" : "memory", made ? 0 : 1);
      if (!made) continue;
      printf("%d bind %s/%d object-error-%d\n", line++, s.name, n, fits ? 0 : 1);
      if (!fits || s.call == NO_READ) continue;
      int e[3];
      extent_of(s, n, e);
      for (const Way& way : kWays) {
        if (s.resource == MIPMAP && !way.normalized) continue;
        std::vector<uint32_t> values;
        for (const Read& r : reads(n, way)) {
          const int i = texel_at(r.at, s, n, way, fault);
          // The short sides: a line has none, a plane one, and layers of lines have only the layer.
          int a = s.call == LINE || s.call == LINE_LOD || s.call == LINES ? 0 : r.a, b = s.call == LINES || s.call == PLANES || s.call == VOLUME ? r.b : 0;
          if (fault == SHORT_SIDES_SWAPPED) std::swap(a, b);
          values.push_back(i < 0 ? 0 : texel(i, a, b));
        }
        printf("%d fetch %s/%d/%s %016llx\n", line++, s.name, n, way.name, (unsigned long long)digest(values));
      }
    }
  }
  return 0;
}
