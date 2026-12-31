// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for float2 -> packed FP16x2 (__float22half2_rn, __floats2half2_rn)
// across asymmetric halfway ties at the normal-to-subnormal boundary, subnormal ties, and overflow ties.
#include <cuda_fp16.h>
#if __has_include(<half.h>)
#include <half.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

float f32_from_bits(uint32_t b) {
  float v;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

void emit(const char* tag, const char* name, __half2 v) {
  unsigned char b[4];
  uint32_t w;
  std::memcpy(b, static_cast<const void*>(&v), 4);
  std::memcpy(&w, static_cast<const void*>(&v), 4);
  const uint16_t lo = __half_as_ushort(__low2half(v));
  const uint16_t hi = __half_as_ushort(__high2half(v));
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
    {"sub_norm_tie_p", 0x387FE000u, 0x387FA000u},      // (1023.5*2^-24 -> 0400 min_norm, 1022.5*2^-24 -> 03FE)
    {"sub_norm_tie_n", 0xB87FA000u, 0xB87FE000u},      // (-1022.5*2^-24 -> 83FE, -1023.5*2^-24 -> 8400)
    {"sub_norm_nbr_p", 0x387FDFFFu, 0x387FE001u},      // (below -> 03FF max_sub, above -> 0400 min_norm)
    {"sub_norm_nbr_n", 0xB87FE001u, 0xB87FDFFFu},      // (above -> 8400, below -> 83FF)
    {"min_sub_tie_p", 0x33000000u, 0x33C00000u},       // (0.5*2^-24 -> 0000, 1.5*2^-24 -> 0002)
    {"min_sub_tie_n", 0xB3C00000u, 0xB3000000u},       // (-1.5*2^-24 -> 8002, -0.5*2^-24 -> 8000)
    {"min_sub_nbr", 0x33000001u, 0xB2FFFFFFu},         // (+above 2^-25 -> 0001, -below 2^-25 -> 8000)
    {"tie_even_odd_p", 0x3F801000u, 0x3F803000u},      // (+even -> 3C00, +odd -> 3C02)
    {"tie_odd_even_p", 0x3F803000u, 0x3F801000u},      // (+odd -> 3C02, +even -> 3C00)
    {"tie_even_odd_n", 0xBF801000u, 0xBF803000u},      // (-even -> BC00, -odd -> BC02)
    {"tie_carry_p", 0x3FFFF000u, 0x3FFFD000u},         // (carry -> 4000, even -> 3FFE)
    {"tie_carry_n", 0xBFFFD000u, 0xBFFFF000u},         // (even -> BFFE, carry -> C000)
    {"nbr_below_above", 0x3F800FFFu, 0x3F801001u},     // (below -> 3C00, above -> 3C01)
    {"ovf_tie_p", 0x477FF000u, 0x477FD000u},           // (odd -> 7C00 +Inf, even -> 7BFE)
    {"ovf_tie_n", 0xC77FD000u, 0xC77FF000u},           // (even -> FBFE, odd -> FC00 -Inf)
    {"signed_zeros", 0x00000000u, 0x80000000u},        // (+0.0, -0.0)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const float fx = f32_from_bits(tc.x);
    const float fy = f32_from_bits(tc.y);
    emit("float2_rn", tc.name, __float22half2_rn(float2{fx, fy}));
    emit("floats_rn", tc.name, __floats2half2_rn(fx, fy));
  }
  return 0;
}
