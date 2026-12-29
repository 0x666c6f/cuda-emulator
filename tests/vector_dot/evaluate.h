// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include <type_traits>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DOT_FN __device__
#else
#include "integer.h"
#define DOT_FN
#endif

struct Input {
  uint32_t a, b, c;
};
struct Output {
  uint32_t words[6];
};
static_assert(sizeof(Input) == 12 && sizeof(Output) == 24);
#define TYPE(name, result, a, b) \
  static_assert(std::is_same_v<decltype(static_cast<result (*)(a, b, result)>(&name)), \
                               result (*)(a, b, result)>);
TYPE(__dp4a, int, char4, char4)
TYPE(__dp4a, unsigned int, uchar4, uchar4)
TYPE(__dp2a_lo, int, short2, char4)
TYPE(__dp2a_lo, unsigned int, ushort2, uchar4)
TYPE(__dp2a_hi, int, short2, char4)
TYPE(__dp2a_hi, unsigned int, ushort2, uchar4)
#undef TYPE

inline DOT_FN Output evaluate(Input input) {
  const auto bytes = [](uint32_t w) {
    return uchar4{uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
  };
  const auto signed_bytes = [](uchar4 v) {
    return char4{int8_t(v.x), int8_t(v.y), int8_t(v.z), int8_t(v.w)};
  };
  const auto a = bytes(input.a), b = bytes(input.b);
  const auto sa = signed_bytes(a), sb = signed_bytes(b);
  const ushort2 halves{uint16_t(input.a), uint16_t(input.a >> 16)};
  const short2 sh{int16_t(halves.x), int16_t(halves.y)};
  const int c = int(input.c);
  return {{uint32_t(__dp4a(sa, sb, c)), __dp4a(a, b, input.c),
           uint32_t(__dp2a_lo(sh, sb, c)), __dp2a_lo(halves, b, input.c),
           uint32_t(__dp2a_hi(sh, sb, c)), __dp2a_hi(halves, b, input.c)}};
}
#undef DOT_FN
