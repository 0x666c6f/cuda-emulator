// SPDX-License-Identifier: Apache-2.0
#include "fp32_pairs.h"
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  const bool corrupt = std::strcmp(argv[1], "single-lane") == 0;
  if (!corrupt && std::strcmp(argv[1], "nominal") != 0) return 1;
  static_assert(sizeof(float2) == 2 * sizeof(uint32_t));
  float2 in[2];
  for (unsigned row = 0; row < 65536; ++row) {
    if (std::fread(in, sizeof in, 1, stdin) != 1) return 2;
    const auto x = in[0], y = in[1];
    float2 out[] = {__fadd2_rn(x, y), __fadd2_rz(x, y), __fadd2_rd(x, y), __fadd2_ru(x, y),
                    __fmul2_rn(x, y), __fmul2_rz(x, y), __fmul2_rd(x, y), __fmul2_ru(x, y)};
    if (corrupt && row == 6) {
      const auto word = emu::bits<uint32_t>(out[4].y);
      out[4].y = emu::bits<float>(word ^ 0x80000000u);
    }
    if (std::fwrite(out, sizeof out, 1, stdout) != 1) return 3;
  }
  return std::fgetc(stdin) != EOF || std::ferror(stdin) || std::fflush(stdout) != 0;
}
