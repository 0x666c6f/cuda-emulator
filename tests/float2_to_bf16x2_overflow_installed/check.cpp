// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for float2 -> packed BF16x2 (__float22bfloat162_rn, __floats2bfloat162_rn)
// across asymmetric finite-to-infinity rounding boundaries near maximum finite BF16 (0x7F7F / 0xFF7F).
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
    {"pos_below_at", 0x7F7F7FFFu, 0x7F7F8000u},    // (+max_finite -> 7F7F, +ovf_thresh -> 7F80)
    {"pos_at_below", 0x7F7F8000u, 0x7F7F7FFFu},    // (+ovf_thresh -> 7F80, +max_finite -> 7F7F)
    {"neg_below_at", 0xFF7F7FFFu, 0xFF7F8000u},    // (-max_finite -> FF7F, -ovf_thresh -> FF80)
    {"neg_at_below", 0xFF7F8000u, 0xFF7F7FFFu},    // (-ovf_thresh -> FF80, -max_finite -> FF7F)
    {"fltmax_nmax", 0x7F7FFFFFu, 0xFF7F7FFFu},     // (+FLT_MAX -> 7F80, -max_finite -> FF7F)
    {"nfltmax_pmax", 0xFF7FFFFFu, 0x7F7F7FFFu},    // (-FLT_MAX -> FF80, +max_finite -> 7F7F)
    {"pos_above_n0", 0x7F7F8001u, 0xFF7F0000u},    // (+ovf+1ulp -> 7F80, -exact_max -> FF7F)
    {"p0_neg_above", 0x7F7F0000u, 0xFF7F8001u},    // (+exact_max -> 7F7F, -ovf+1ulp -> FF80)
    {"pinf_nmax", 0x7F800000u, 0xFF7F7FFFu},       // (+Inf -> 7F80, -max_finite -> FF7F)
    {"pmax_ninf", 0x7F7F7FFFu, 0xFF800000u},       // (+max_finite -> 7F7F, -Inf -> FF80)
    {"pos_fltmax_pair", 0x7F7F0000u, 0x7F7FFFFFu}, // (+exact_max -> 7F7F, +FLT_MAX -> 7F80)
    {"neg_fltmax_pair", 0xFF7FFFFFu, 0xFF7F0000u}, // (-FLT_MAX -> FF80, -exact_max -> FF7F)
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
