// SPDX-License-Identifier: Apache-2.0
// Manual comparison with independent binary64 math. This is a diagnostic,
// not a claim that the system exp2 is correctly rounded.
#include "approx_ftz.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using U = uint32_t;
using emu::bits;

struct Stats {
  uint64_t n = 0, differences = 0, worst = 0;
  U first = 0, observed = 0, reference = 0;
  void add(U w, float got, double expected) {
    ++n;
    const U a = bits<U>(got);
    U b = bits<U>(float(expected));
    if ((b & 0x7fffffffu) < 0x800000) b &= 0x80000000u;
    if (a == b) return;
    if (!differences++) { first = w; observed = a; reference = b; }
    const U gap = a < b ? b - a : a - b;
    if (gap > worst) worst = gap;
  }
  void report(const char* label) const {
    std::printf("%s: %llu inputs, %llu differences, max %llu, first %08x got %08x reference %08x\n",
                label, (unsigned long long)n, (unsigned long long)differences,
                (unsigned long long)worst, first, observed, reference);
  }
};

int main(int argc, char** argv) {
  // Eight independent intervals for parallel runs. Each represents one
  // eighth of both signs of ex2 and of the normalized reciprocal grids.
  if (argc != 2 || !argv[1][0] || argv[1][1] || argv[1][0] < '0' || argv[1][0] > '7') return 2;
  const U part = argv[1][0] - '0';
  Stats exp, inv, root;
  constexpr U start = 0x32800000, span = (0x43000000 - start) / 8;
  for (U v = start + span * part; v < start + span * (part+1); ++v) {
    for (U s = 0; s < 2; ++s) {
      const U w = v | (s << 31);
      const float x = bits<float>(w);
      exp.add(w, emu::portable_approx::ex2_approx_ftz(x), std::exp2(double(x)));
    }
  }
  for (U f = part << 20; f < (part+1) << 20; ++f) {
    for (U e = 127; e <= 128; ++e) {
      const U w = (e << 23) | f;
      const float x = bits<float>(w);
      if (e == 127) inv.add(w, emu::portable_approx::rcp_approx_ftz(x), 1.0 / double(x));
      root.add(w, emu::portable_approx::rsqrt_approx_ftz(x), 1.0 / std::sqrt(double(x)));
    }
  }
  exp.report("ex2");
  inv.report("rcp");
  root.report("rsqrt");
  return exp.worst > 1 || inv.worst || root.worst;
}
