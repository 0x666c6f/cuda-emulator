// SPDX-License-Identifier: Apache-2.0
#include "approx_ftz.h"
#include <cfenv>
#include <cstdio>
#include <cstdint>
#include <initializer_list>

namespace {
using U = uint32_t;
using emu::bits;

struct Triple { U e, r, s; };

Triple eval(U word) {
  const float x = bits<float>(word);
  return {bits<U>(emu::portable_approx::ex2_approx_ftz(x)),
          bits<U>(emu::portable_approx::rcp_approx_ftz(x)),
          bits<U>(emu::portable_approx::rsqrt_approx_ftz(x))};
}
}  // namespace

int main() {
  const int initial = std::fegetround();
  if (initial != FE_TONEAREST) return 2;
  U x;
  while (std::fread(&x, sizeof x, 1, stdin) == 1) {
    const Triple ref = eval(x);
    for (int mode : {FE_DOWNWARD, FE_TOWARDZERO, FE_UPWARD}) {
      if (std::fesetround(mode)) return 3;
      const Triple other = eval(x);
      if (other.e != ref.e || other.r != ref.r || other.s != ref.s) return 4;
    }
    if (std::fesetround(initial)) return 5;
    // In the supported interval, exercise both correction sequences
    // under nearest rounding. They are separate from the seed operations.
    const float y = bits<float>(x);
    U inv = 0, root = 0;
    if ((x & 0x7fffffffu) >= 0x21800000 && (x & 0x7fffffffu) <= 0x71800000) {
      const float r = bits<float>(ref.r);
      inv = bits<U>(emu::fma_rn(r, emu::fma_rn(-y, r, 1.0f), r));
      if (!(x >> 31)) {
        const float q = bits<float>(ref.s);
        const float t = emu::mul_rn(y, q);
        root = bits<U>(emu::fma_rn(emu::fma_rn(-t, t, y), emu::mul_rn(0.5f, q), t));
      }
    }
    const U out[] = {x, ref.e, ref.r, ref.s, inv, root};
    if (std::fwrite(out, sizeof out, 1, stdout) != 1) return 6;
  }
  return std::ferror(stdin) || std::fflush(stdout);
}
