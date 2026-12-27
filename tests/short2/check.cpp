#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <type_traits>

#include "cuda_emu.h"

static_assert(std::is_trivial_v<short2> && std::is_standard_layout_v<short2>);
static_assert(sizeof(short2) == 4 && alignof(short2) == 4);
static_assert(offsetof(short2, x) == 0 && offsetof(short2, y) == 2);
static_assert(std::is_same_v<decltype(short2::x), short> && std::is_same_v<decltype(short2::y), short>);
static_assert(std::is_same_v<decltype(&make_short2), short2 (*)(short, short)>);

static bool check(short x, short y, uint32_t expected) {
  const short2 pair = make_short2(x, y);
  uint32_t word;
  memcpy(&word, &pair, sizeof word);
  if (pair.x == x && pair.y == y && word == expected) return true;
  fprintf(stderr, "(%d, %d) expected %08x, got %08x\n", x, y, expected, word);
  return false;
}

int main() {
  if (!check(-32768, 32767, 0x7fff8000u) || !check(32767, -32768, 0x80007fffu) ||
      !check(-1, 0, 0x0000ffffu) || !check(0, -1, 0xffff0000u) ||
      !check(0x1234, -0x2153, 0xdead1234u) || !check(-1, -1, 0xffffffffu)) return 1;

  // Every 16-bit pattern in each lane. The two lanes always differ.
  for (int x = -32768; x <= 32767; ++x) {
    const int y = -1 - x;
    const uint32_t word = uint16_t(x) | (uint32_t(uint16_t(y)) << 16);
    if (!check(short(x), short(y), word)) return 1;
  }
  puts("6 fixed pairs and 65536 complementary pairs passed");
}
