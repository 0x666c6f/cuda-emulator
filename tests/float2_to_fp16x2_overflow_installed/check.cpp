// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for float2 -> packed FP16x2 (__float22half2_rn, __floats2half2_rn)
// across asymmetric finite-to-infinity rounding boundaries near maximum finite FP16 (65504.0 = 0x7BFF / 0xFBFF).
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
    {"pos_below_at", 0x477FEFFFu, 0x477FF000u},    // (+max_finite -> 7BFF, +65520 -> 7C00)
    {"pos_at_below", 0x477FF000u, 0x477FEFFFu},    // (+65520 -> 7C00, +max_finite -> 7BFF)
    {"neg_below_at", 0xC77FEFFFu, 0xC77FF000u},    // (-max_finite -> FBFF, -65520 -> FC00)
    {"neg_at_below", 0xC77FF000u, 0xC77FEFFFu},    // (-65520 -> FC00, -max_finite -> FBFF)
    {"p65536_nmax", 0x47800000u, 0xC77FEFFFu},     // (+65536 -> 7C00, -max_finite -> FBFF)
    {"n65536_pmax", 0xC7800000u, 0x477FEFFFu},     // (-65536 -> FC00, +max_finite -> 7BFF)
    {"pos_above_n0", 0x477FF001u, 0xC77FE000u},    // (+ovf+1ulp -> 7C00, -65504 -> FBFF)
    {"p0_neg_above", 0x477FE000u, 0xC77FF001u},    // (+65504 -> 7BFF, -ovf+1ulp -> FC00)
    {"fltmax_nmax", 0x7F7FFFFFu, 0xC77FEFFFu},     // (+FLT_MAX -> 7C00, -max_finite -> FBFF)
    {"pmax_nfltmax", 0x477FEFFFu, 0xFF7FFFFFu},    // (+max_finite -> 7BFF, -FLT_MAX -> FC00)
    {"pinf_nmax", 0x7F800000u, 0xC77FE000u},       // (+Inf -> 7C00, -65504 -> FBFF)
    {"pmax_ninf", 0x477FE000u, 0xFF800000u},       // (+65504 -> 7BFF, -Inf -> FC00)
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
