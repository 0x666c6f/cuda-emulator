/* The level of the gradient reads that take several samples, by the rule of a GB10 and with the arithmetic of emu/texture.cpp: that file is
 * a part of the programs that include this one. aniso_level.cpp and aniso_samples.cpp replay it.
 *
 * The rule: the length of the footprint is the one that gives the level of a read with one sample. Its area is the determinant of the two
 * derivatives, and area / length is the width, or the length where that is less. The level is that of the width, or of
 * length / maxAnisotropy where that is larger.
 */
#pragma once
#include "../../emu/texture.cpp"

using namespace emu;

enum Fault { NONE, NEXT_LEVEL, LEVEL_BEFORE, ONE_SAMPLE, NO_LIMIT, EXACT_LIMIT, EXACT_AREA, WIDER_THAN_LONG, OVER_EDGE, FAULTS };

/* 256 log2 of the limits 2, 4, 6, 8, 10, 12 and 16, cut to sixteenths of a level. */
static int32_t limit_level(unsigned limit, int fault = NONE) {
  static const int32_t cut[] = {256, 512, 656, 768, 848, 912, 912, 1024}, exact[] = {256, 512, 662, 768, 850, 918, 918, 1024};
  const unsigned at = (limit < 16 ? limit : 16) / 2 - 1;
  return fault == EXACT_LIMIT ? exact[at] : cut[at];
}
/* a * b as the unit multiplies a derivative and a side: scaled10 has the same rows. */
static double product10(double a, double b) {
  if (a == 0 || b == 0) return 0;
  const int ea = ilogb(a) - 9, eb = ilogb(b) - 9;
  const uint32_t m = uint32_t(ldexp(fabs(a), -ea)), n = uint32_t(ldexp(fabs(b), -eb));
  uint32_t eighths = 7;
  for (int i = 0; i < 10; i++)
    if (n >> i & 1u) eighths += m << i >> 6;
  const double p = cut10(ldexp(eighths, ea + eb + 9 - 3));
  return (a < 0) != (b < 0) ? -p : p;
}
/* 256 log2, by the table of the levels. */
static int32_t log256(double v) {
  if (!(v > 0)) return kNoLevel;
  const int e = ilogb(v);
  return e * 256 + kLog2[int(ldexp(v, 8 - e)) - 256];
}
/* The level of the width of a footprint, whose length has the level `length`. */
static int32_t level_of_width(const Vector& a, const Vector& b, int32_t length, int fault = NONE) {
  const double area = fault == EXACT_AREA ? fabs(a.at[0] * b.at[1] - a.at[1] * b.at[0]) : std::min(sum10(product10(a.at[0], b.at[1]), -product10(a.at[1], b.at[0])), 0x1p32 - 0x1p22);
  const int32_t width = area > 0 ? log256(area) - length : kNoLevel;
  return fault == WIDER_THAN_LONG ? width : std::min(width, length); // near a circle
}
/* The level of a footprint on one plane, from its two derivatives in texels. */
static int32_t level_of_many(const Vector& a, const Vector& b, unsigned limit, int fault = NONE) {
  const int32_t length = level_of(a, b);
  if (length == kNoLevel || fault == ONE_SAMPLE) return length;
  const int32_t width = level_of_width(a, b, length, fault);
  return fault == NO_LIMIT ? width : std::max(width, length - limit_level(limit, fault));
}
