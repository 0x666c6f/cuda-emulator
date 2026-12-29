#include "cuda_bf16.h"
#include "calls.h"
#include <cstdio>

#ifdef TEST_BF16
using Pair = __nv_bfloat162;
#else
using Pair = half2;
#endif

int main() {
  for (uint32_t index = 0; index < 65536; ++index) {
    Input record = input(index);
    const Pair a{{record.h[0]}, {record.h[1]}};
    const Pair b{{record.h[2]}, {record.h[3]}};
    const Pair c{{record.h[4]}, {record.h[5]}};
    const auto scalar_split = __hadd_rn(__hmul_rn(a.x, b.x), c.x);
    const auto pair_split = __hadd2_rn(__hmul2_rn(a, b), c);
#ifdef INJECT_SPLIT
    const auto scalar = scalar_split;
    const auto pair = pair_split;
#else
    const auto scalar = __hfma(a.x, b.x, c.x);
    const auto pair = __hfma2(a, b, c);
#endif
    const uint16_t words[] = {record.h[0], record.h[1], record.h[2], record.h[3],
                              record.h[4], record.h[5], scalar.code, pair.x.code, pair.y.code,
                              scalar_split.code, pair_split.x.code, pair_split.y.code};
    if (fwrite(words, sizeof words, 1, stdout) != 1) return 1;
  }
  return fflush(stdout) == EOF;
}
