// Feed the same operands to each host rounding mode. Expectations stay outside this binary.
#include <cfenv>
#include <initializer_list>
#include <cstdio>
#include <cstdint>
#include "api.h"
#include "sqrt_bf16_rn.h"

int main() {
  emu::require_build();
  const int initial = std::fegetround();
  if (initial < 0) return 2;
  // Native-endian records, generated locally. Three inputs: radicand, high, low.
  uint32_t v[3];
  unsigned count = 0;
  for (;;) {
    const size_t n = std::fread(v, 1, sizeof v, stdin);
    if (!n && std::feof(stdin) && !std::ferror(stdin)) break;
    if (n != sizeof v) return 3;
    uint32_t out[4] = {};
    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      if (std::fesetround(mode)) return 4;
      const float a = emu::bits<float>(v[1]), b = emu::bits<float>(v[2]);
      const uint32_t got[] = {emu::bits<uint32_t>(__fsqrt_rn(emu::bits<float>(v[0]))),
                              emu::bf16_rn(a), emu::bf16_rn(b), emu::bf16x2_rn(a, b)};
      for (int j = 0; j < 4; ++j) {
        if (mode == FE_TONEAREST) out[j] = got[j];
        if (out[j] != got[j]) return 5;
      }
    }
    if (std::fwrite(out, 1, sizeof out, stdout) != sizeof out) return 6;
    ++count;
  }
  return !count || std::fesetround(initial) || std::fflush(stdout) ? 7 : 0;
}
