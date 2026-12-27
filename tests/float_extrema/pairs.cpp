// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include "float_extrema.h"

namespace {
using emu::extrema::fmaxf;
using emu::extrema::fminf;

float maximum(float ak, float other) {
  const float red[1][1] = {{other}};
  const unsigned w = 0;
#include "maximum.inc"
  return ak;
}

float minimum(float thr, float s_kth) {
#include "minimum.inc"
  return lo;
}
}  // namespace

int main() {
  uint32_t pair[2];
  while (fread(pair, sizeof *pair, 2, stdin) == 2) {
    const float a = emu::bits<float>(pair[0]), b = emu::bits<float>(pair[1]);
    const uint32_t out[] = {emu::bits<uint32_t>(maximum(a, b)), emu::bits<uint32_t>(minimum(a, b))};
    if (fwrite(out, sizeof *out, 2, stdout) != 2) return 1;
  }
  return ferror(stdin) ? 1 : 0;
}
