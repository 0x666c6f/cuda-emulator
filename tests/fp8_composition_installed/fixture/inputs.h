// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace {
using U = uint32_t;

// Independent literal inputs and their exact expected codes and values.
// The first two singles straddle two different midpoints. The halves
// are what rounding those singles to binary16 first would produce.
struct Entry {
  U single, half;
  U direct, via;
  int eighths, via_eighths;
};
constexpr Entry dense[] = {
    {0x3f880001, 0x3c40, 0x39, 0x38,   9,   8},
    {0xbf97ffff, 0xbcc0, 0xb9, 0xba,  -9, -10},
    {0x40000000, 0x4000, 0x40, 0x40,  16,  16},
    {0xbf000000, 0xb800, 0xb0, 0xb0,  -4,  -4},
    {0x3f800000, 0x3c00, 0x38, 0x38,   8,   8},
    {0xc0000000, 0xc000, 0xc0, 0xc0, -16, -16},
    {0x3f000000, 0x3800, 0x30, 0x30,   4,   4},
    {0x3fc00000, 0x3e00, 0x3c, 0x3c,  12,  12},
};

struct Element {
  U raw, code;
  int units;  // 2^-9, ignored for NaNs
};
Element element(bool a, U i, U k, bool half, bool special) {
  if (!special) {
    const Entry& e = dense[(a ? k + i + k / 8 + i / 8 : 3 * k + i + 1 + k / 4) % 8];
    return half ? Element{e.half, e.via, 64 * e.via_eighths}
                : Element{e.single, e.direct, 64 * e.eighths};
  }
  if (a && i == 5 && k == 11) return {half ? 0xfc01u : 0xff800001u, 127, 0};
  if (!a && i == 6 && k == 22) return {half ? 0x7e01u : 0x7fc12345u, 127, 0};
  const U sign = (i % 2) * (half ? 0x8000u : 0x80000000u), s = (i % 2) * 128;
  const int dir = i % 2 ? -1 : 1;
  if (a && k == 0) return {sign | (half ? 0x7c00u : 0x7f800000u), s + 126, dir * 448 * 512};
  if (a && k == 1) return {half ? 0x1800u : 0x3b000000u, 1, 1};
  if (!a && k < 2) return {sign | (half ? 0x3c00u : 0x3f800000u), s + 56, dir * 512};
  return {sign, s, 0};
}
}  // namespace
