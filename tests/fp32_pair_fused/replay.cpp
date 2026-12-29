// SPDX-License-Identifier: Apache-2.0
#include "fp32_pairs.h"
#include <cstdio>
#include <cstring>

using Call = float2 (*)(float2, float2, float2);

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const bool split = std::strcmp(argv[1], "split") == 0;
  const bool swap = std::strcmp(argv[1], "swap") == 0;
  if (!split && !swap && std::strcmp(argv[1], "fused") != 0) return 2;
  const Call fused[] = {__ffma2_rn, __ffma2_rz, __ffma2_rd, __ffma2_ru};
  const Call separate[] = {
      [](float2 a, float2 b, float2 c) { return __fadd2_rn(__fmul2_rn(a, b), c); },
      [](float2 a, float2 b, float2 c) { return __fadd2_rz(__fmul2_rz(a, b), c); },
      [](float2 a, float2 b, float2 c) { return __fadd2_rd(__fmul2_rd(a, b), c); },
      [](float2 a, float2 b, float2 c) { return __fadd2_ru(__fmul2_ru(a, b), c); },
  };
  uint32_t in[6];
  for (;;) {
    const auto count = std::fread(in, 1, sizeof in, stdin);
    if (!count) break;
    if (count != sizeof in) return 3;
    const auto f = [](uint32_t w) { return emu::bits<float>(w); };
    const float2 a{f(in[0]), f(in[3])}, b{f(in[1]), f(in[4])}, c{f(in[2]), f(in[5])};
    for (Call call : (split ? separate : fused)) {
      const auto pair = call(a, b, c);
      const uint32_t out[] = {emu::bits<uint32_t>(swap ? pair.y : pair.x),
                              emu::bits<uint32_t>(swap ? pair.x : pair.y)};
      if (std::fwrite(out, sizeof out, 1, stdout) != 1) return 1;
    }
  }
  return std::ferror(stdin) || std::fflush(stdout) == EOF;
}
