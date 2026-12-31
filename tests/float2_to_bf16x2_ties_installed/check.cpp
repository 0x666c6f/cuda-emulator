// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for float2 -> packed BF16x2 (__float22bfloat162_rn, __floats2bfloat162_rn)
// across asymmetric halfway ties with opposite parity, subnormal ties, and overflow ties.
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

float f32_from_bits(uint32_t b) {
  float v;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

void emit(const char* tag, const char* name, __nv_bfloat162 v) {
  unsigned char b[4];
  uint32_t w;
  std::memcpy(b, static_cast<const void*>(&v), 4);
  std::memcpy(&w, static_cast<const void*>(&v), 4);
  const uint16_t lo = __bfloat16_as_ushort(__low2bfloat16(v));
  const uint16_t hi = __bfloat16_as_ushort(__high2bfloat16(v));
  std::printf("%s %s %02x%02x%02x%02x %08x %04x %04x\n",
              tag, name,
              unsigned(b[0]), unsigned(b[1]), unsigned(b[2]), unsigned(b[3]),
              w, unsigned(lo), unsigned(hi));
}

struct Case {
  const char* name;
  uint32_t x;
  uint32_t y;
};

constexpr Case kCases[] = {
    {"tie_even_odd_p", 0x3F808000u, 0x3F818000u},      // (+even tie -> 3F80, +odd tie -> 3F82)
    {"tie_odd_even_p", 0x3F818000u, 0x3F808000u},      // (+odd tie -> 3F82, +even tie -> 3F80)
    {"tie_even_odd_n", 0xBF808000u, 0xBF818000u},      // (-even tie -> BF80, -odd tie -> BF82)
    {"tie_odd_n_even_p", 0xBF818000u, 0x3F808000u},    // (-odd tie -> BF82, +even tie -> 3F80)
    {"tie_carry_p", 0x3FFF8000u, 0x3FFE8000u},         // (carry to 4000, even stays 3FFE)
    {"tie_carry_n", 0xBFFE8000u, 0xBFFF8000u},         // (even stays BFFE, carry to C000)
    {"nbr_below_above_p", 0x3F807FFFu, 0x3F808001u},   // (below -> 3F80, above -> 3F81)
    {"nbr_above_below_n", 0xBF808001u, 0xBF807FFFu},   // (above -> BF81, below -> BF80)
    {"sub_tie_p", 0x00008000u, 0x00018000u},           // (even sub tie -> 0000, odd sub tie -> 0002)
    {"sub_tie_n", 0x80018000u, 0x80008000u},           // (-odd sub tie -> 8002, -even sub tie -> 8000)
    {"sub_norm_tie_p", 0x007F8000u, 0x007E8000u},      // (odd -> 0080 min_norm, even -> 007E)
    {"sub_norm_tie_n", 0x807E8000u, 0x807F8000u},      // (even -> 807E, odd -> 8080 -min_norm)
    {"ovf_tie_p", 0x7F7F8000u, 0x7F7E8000u},           // (odd -> 7F80 +Inf, even -> 7F7E)
    {"ovf_tie_n", 0xFF7E8000u, 0xFF7F8000u},           // (even -> FF7E, odd -> FF80 -Inf)
    {"signed_zeros", 0x00000000u, 0x80000000u},        // (+0.0, -0.0)
    {"tiny_zero_nbr", 0x80007FFFu, 0x00008001u},       // (-0.0, +0x0001)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const float fx = f32_from_bits(tc.x);
    const float fy = f32_from_bits(tc.y);
    emit("float2_rn", tc.name, __float22bfloat162_rn(float2{fx, fy}));
    emit("floats_rn", tc.name, __floats2bfloat162_rn(fx, fy));
  }
  return 0;
}
