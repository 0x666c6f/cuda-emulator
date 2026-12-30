// SPDX-License-Identifier: Apache-2.0
// min_max_narrow > answers.bin    the words of narrow.h, form after form, as capture.cu writes them. ORDER: 0 cuda_emu.h alone, 1 and 2 with device_math.h behind it and before it
#if ORDER == 2
#include "device_math.h"
#endif
#include "cuda_emu.h"
#if ORDER == 1
#include "device_math.h"
#endif
#include <cstdio>
#include "narrow.h"

int main() {
  static Words r[kPairs];
#define X(k, f, T)                                                                              \
  for (uint32_t i = 0; i < kPairs; ++i) r[i] = words(f(number<T>(i >> 8), number<T>(i & 255u))); \
  if (std::fwrite(r, sizeof r, 1, stdout) != 1) return 1;
  FORMS(X)
}
