// SPDX-License-Identifier: Apache-2.0
// tanh_approx half|bf16: the 65,536 answers of htanh_approx, each a word of 16 bits. h2tanh_approx has to give them in both halves. The host's rounding turns with the word, and has no part in an answer.
#include "cuda_bf16.h"

#include <fenv.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

template <class T, class T2>
static uint16_t answer(uint32_t w) {
  const T one{uint16_t(w)}, other{uint16_t(w * 40503 + 12345)};
  const T2 pair = h2tanh_approx(T2{one, other});
  const uint16_t r = htanh_approx(one).code;
  if (pair.x.code != r || pair.y.code != htanh_approx(other).code) exit(4);
  return r;
}

int main(int argc, char** argv) {
  if (argc != 2 || (strcmp(argv[1], "half") && strcmp(argv[1], "bf16"))) return 2;
  static uint16_t out[65536];
  const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
  for (int turn = 0; turn < 4; ++turn)
    for (uint32_t w = 0; w < 65536; ++w) {
      fesetround(modes[(w + turn) % 4]);
      const uint16_t r = argv[1][0] == 'h' ? answer<half, half2>(w) : answer<__nv_bfloat16, __nv_bfloat162>(w);
      if (turn && r != out[w]) return 3;
      out[w] = r;
    }
  fesetround(FE_TONEAREST);
  return fwrite(out, 2, 65536, stdout) != 65536;
}
