// Reads at the corners of a seamless cubemap: what corner.cu asks a GB10 for, and reference.cpp works out.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <vector>

namespace corner {
constexpr int kSide = 8, kTexels = kSide * kSide * 6;
struct Direction {
  float at[3];
};
/* Of each face the four corners. First 288 reads with one coordinate exactly in the middle of the last texel, and the other there or beyond: a corner then has
 * texels without a weight. Then 288 with both beyond, in steps that are not alike: the missing fourth texel has a weight. */
inline std::vector<Direction> directions() {
  std::vector<Direction> all;
  for (const bool both : {false, true})
    for (int face = 0; face < 6; face++)
      for (int a = 0; a < 4; a++)
        for (int turn = 0; turn < 2; turn++)
          for (int k = 0; k < 6; k++) {
            const float beyond = k ? 0.875f + k * 0.02f + 0.005f : 0.875f;
            const float first = both ? 0.875f + (6 - k) * 5 / 256.0f : 0.875f, second = both ? 0.875f + (k * k + 1) / 256.0f : beyond;
            const float on = a & 1 ? first : -first, off = a & 2 ? second : -second;
            Direction d;
            d.at[face / 2] = face & 1 ? -1.0f : 1.0f;
            d.at[(face / 2 + 1) % 3] = turn ? on : off;
            d.at[(face / 2 + 2) % 3] = turn ? off : on;
            all.push_back(d);
          }
  return all;
}
/* Four channels, in the bits of FP32. One face is marked. x is 1, and NaN with some payload on the marked face; y is a number of its own for each texel; z is
 * that number, and infinite on the marked face; w is that too, and minus infinity on the face after it. The numbers are whole, from 1,024 to 1,407: their blends
 * are exact in FP32, and FP16 holds them. */
inline uint32_t texel(int marked, int face, int x, int y, int channel) {
  const float number = float(1024 + (face * kSide + y) * kSide + x);
  const bool here = face == marked;
  uint32_t bits;
  memcpy(&bits, &number, 4);
  if (channel == 0) return here ? 0x7FC02000u + (uint32_t(y * kSide + x) << 13) : 0x3F800000u;
  if (channel >= 2 && here) return 0x7F800000u;
  if (channel == 3 && face == (marked + 1) % 6) return 0xFF800000u;
  return bits;
}
/* The same in FP16, which holds each of them. */
inline uint16_t half_of(uint32_t bits) {
  const uint32_t sign = bits >> 16 & 0x8000u, e = bits >> 23 & 255u;
  return uint16_t(sign | (e == 255 ? 0x7C00u : (e - 112) << 10) | (bits >> 13 & 1023u));
}
} // namespace corner
