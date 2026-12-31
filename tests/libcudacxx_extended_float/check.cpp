// SPDX-License-Identifier: Apache-2.0
// libcu++ of CCCL 3.5 with its FP16 and BF16 support on, behind nvcc.h: cuda::std::numeric_limits, the classification functions and
// cuda::std::bit_cast for __half and __nv_bfloat16, for every word. check.py holds the answers to IEEE's definitions.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cstdio>

template <class T> static uint16_t word(T v) { return cuda::std::bit_cast<uint16_t>(v); }

template <class T> static void report(const char* name) {
  using L = cuda::std::numeric_limits<T>;
  std::printf("%s specialized %d\n", name, int(L::is_specialized));
  if constexpr (L::is_specialized) {
  std::printf("%s fields %d %d %d %d %d %d %d %d %d %d %d %d\n", name, L::digits, L::digits10, L::max_digits10, L::radix, L::min_exponent,
              L::min_exponent10, L::max_exponent, L::max_exponent10, int(L::is_signed), int(L::is_bounded), int(L::has_infinity),
              int(L::has_quiet_NaN));
  std::printf("%s words %04x %04x %04x %04x %04x %04x %d\n", name, word(L::min()), word(L::max()), word(L::lowest()), word(L::epsilon()),
              word(L::infinity()), word(L::denorm_min()), int(cuda::std::isnan(L::quiet_NaN())));
  unsigned long long sum = 0;
  for (uint32_t w = 0; w < 0x10000; ++w) {
    const T v = cuda::std::bit_cast<T>(uint16_t(w));
    const int c = cuda::std::fpclassify(v);
    const int k = c == FP_NAN ? 0 : c == FP_INFINITE ? 1 : c == FP_ZERO ? 2 : c == FP_SUBNORMAL ? 3 : c == FP_NORMAL ? 4 : 9;
    std::printf("%s %04x %d%d%d%d%d%d%d\n", name, unsigned(w), k, int(cuda::std::isnan(v)), int(cuda::std::isinf(v)),
                int(cuda::std::isfinite(v)), int(cuda::std::isnormal(v)), int(cuda::std::signbit(v)), int(word(v) == w));
    sum += k;
  }
  std::printf("%s done %llu\n", name, sum);
  }
}

int main() {
  static_assert(cuda::std::is_same_v<decltype(word(__half{})), uint16_t>, "a word of 16 bits");
  report<__half>("half");
  report<__nv_bfloat16>("bf16");
}
