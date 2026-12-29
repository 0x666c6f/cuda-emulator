// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp4.h>
#include <cstdio>
#include <cstring>

// Same input order as the GB10 run table for subnormals, infinities,
// signed zero and every FP32 NaN payload. Emit each change in FP4 code.
int main() {
  unsigned previous = 256;
  for (unsigned i = 0; i < (1u << 25); ++i) {
    unsigned bits = (i & 0x7fffff) | ((i & 0x800000) << 8);
    if (i & 0x1000000) bits |= 0x7f800000;
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    const unsigned code = __nv_fp4_e2m1(x).__x;
    if (code != previous) std::printf("%u %u\n", i, code);
    previous = code;
  }
  return std::printf("%u\n", 1u << 25) < 0;
}
