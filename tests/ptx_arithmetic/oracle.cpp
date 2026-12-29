// SPDX-License-Identifier: Apache-2.0
// Check the FTZ corpus directly as rational distances from 2^-126.
// No CUDA headers and no host or emulator floating-point operations.
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using U = uint32_t;
using L = uint64_t;

static U read(FILE* f) {
  U x;
  if (!f || fread(&x, sizeof(x), 1, f) != 1) std::exit(2);
  return x;
}

static void finish(FILE* f) {
  if (fgetc(f) != EOF || !feof(f) || ferror(f) || fclose(f)) std::exit(3);
}

int main() {
  FILE* in = fopen("gap.in", "rb");
  FILE* out = fopen("gap.out", "rb");
  constexpr U unit = 1u << 23;
  U errors[4] = {}, early[4] = {}, late[4] = {}, ties[4] = {};
  for (U i = 0; i < 2 * unit; ++i) {
    const U m = unit + (i >> 1), neg = i & 1;
    const U x = read(in), t = read(in) - 0x3e800000u, d = read(in);
    if (x != (m | (neg << 31)) || t < unit || t >= 2 * unit || d != 0x3f800001u + (i >> 1)) return 4;
    const L gap = (1ull << 47) - L(m) * t;
    if (gap < 1 || gap > m) return 5;
    const U observed = read(out);
    if (read(out)) return 6;
    for (U op = 0; op < 4; ++op) {
      // Distance measured in steps of the FP32 subnormal spacing.
      const L num = op == 3 ? unit : op == 0 ? gap : 2 * gap;
      const L den = op == 3 ? m + 1 : 2 * unit;
      ties[op] += 4 * num == den || 2 * num == den;
      for (U k = 0; k < 4; ++k) {
        const U code = (observed >> (8 * op + 2 * k)) & 3;
        const bool outward = k == (neg ? 2u : 3u);
        const bool keep = k ? outward && 2 * num < den : 4 * num <= den;
        const bool usual = k ? outward && num < den : 2 * num <= den;
        errors[op] += code != (2 * neg + keep);
        early[op] += code != (2 * neg);
        late[op] += code != (2 * neg + usual);
      }
    }
  }
  finish(in);
  finish(out);
  const char* ops[] = {"mul", "fma", "mad", "div"};
  U bad = 0;
  for (U j = 0; j < 4; ++j) {
    printf("%s %u mismatches, %u at cutoffs, %u reject early flush, %u reject gradual rounding\n",
           ops[j], errors[j], ties[j], early[j], late[j]);
    bad += errors[j];
    if (!late[j]) return 7;
  }
  return bad != 0;
}
