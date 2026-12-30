// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstring>
#include "cuda_runtime.h"

#if DEVICE_MATH_FIRST
#include "device_math.h"
#include "approx_ftz.h"
#else
#include "approx_ftz.h"
#include "ptx_inline.h"
#include "device_math.h"
#endif
#include "ptx_traps.h"

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  const bool corrupt = std::strcmp(argv[1], "wrong-output") == 0;
  if (!corrupt && std::strcmp(argv[1], "nominal") != 0) return 1;
  uint32_t word;
  while (std::fread(&word, sizeof word, 1, stdin) == 1) {
    const float x = emu::bits<float>(word);
    float translated;
    asm volatile("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(translated) : "f"(x));
    uint32_t results[] = {emu::bits<uint32_t>(emu::rsqrt_approx_ftz(x)),
                          emu::bits<uint32_t>(translated)};
    if (corrupt && word == 0x80000000u) results[1] ^= 0x80000000u;
    if (std::fwrite(results, sizeof results, 1, stdout) != 1) return 2;
  }
  return std::ferror(stdin) || std::fflush(stdout) != 0;
}
