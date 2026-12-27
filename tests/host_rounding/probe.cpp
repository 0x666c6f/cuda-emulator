// Build with g++ -std=c++17 -O2 -frounding-math -ffp-contract=off -Iemu -Iemu/include
// Characterize the current scalar implementation. Only nearest is a supported mode.
#include <cfenv>
#include <cstdio>
#include "cuda_emu.h"

int main() {
  const struct {
    int mode;
    const char* name;
    uint32_t expected[3];
  } cases[] = {
      {FE_TONEAREST, "nearest", {0x3f800000, 0x3f800000, 0x3f801000}},
      {FE_UPWARD, "up", {0x3f800001, 0x3f800000, 0x3f801001}},
      {FE_DOWNWARD, "down", {0x3f800000, 0x3f7fffff, 0x3f801000}},
      {FE_TOWARDZERO, "zero", {0x3f800000, 0x3f7fffff, 0x3f801000}},
  };
  volatile float one = 1.0f, plus = 0x1p-25f, minus = -0x1p-26f, x = __uint_as_float(0x3f800800);
  uint32_t got[4][3] = {};
  std::fenv_t saved;
  const int initial = std::fegetround();
  if (initial < 0 || std::fegetenv(&saved)) return 2;
  bool ok = true;
  for (int i = 0; i < 4; ++i) {
    if (std::fesetround(cases[i].mode) || std::fegetround() != cases[i].mode) {
      ok = false;
      break;
    }
    got[i][0] = __float_as_uint(__fadd_rn(one, plus));
    got[i][1] = __float_as_uint(__fadd_rn(one, minus));
    got[i][2] = __float_as_uint(__fmul_rn(x, x));
  }
  if (std::fesetenv(&saved) || std::fegetround() != initial || !ok) return 2;
  for (int i = 0; i < 4; ++i) {
    std::printf("%s %08x %08x %08x\n", cases[i].name, got[i][0], got[i][1], got[i][2]);
    for (int j = 0; j < 3; ++j) ok &= got[i][j] == cases[i].expected[j];
  }
  return ok ? 0 : 1;
}
