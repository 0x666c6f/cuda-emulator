// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for float2 -> packed BF16x2 (__float22bfloat162_rn, __floats2bfloat162_rn)
// across asymmetric signed-underflow pairs distinguishing signed zero (0x0000/0x8000) from least signed subnormal (0x0001/0x8001).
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
    {"pos_zero_vs_sub", 0x00008000u, 0x00008001u},      // (+0.0 -> 0000, +least_sub -> 0001)
    {"pos_sub_vs_zero", 0x00008001u, 0x00008000u},      // (+least_sub -> 0001, +0.0 -> 0000)
    {"neg_zero_vs_sub", 0x80008000u, 0x80008001u},      // (-0.0 -> 8000, -least_sub -> 8001)
    {"neg_sub_vs_zero", 0x80008001u, 0x80008000u},      // (-least_sub -> 8001, -0.0 -> 8000)
    {"min_f32_pm", 0x00000001u, 0x80000001u},           // (+FLT_TRUE_MIN -> 0000, -FLT_TRUE_MIN -> 8000)
    {"min_f32_mp", 0x80000001u, 0x00000001u},           // (-FLT_TRUE_MIN -> 8000, +FLT_TRUE_MIN -> 0000)
    {"below_half_pm", 0x00007FFFu, 0x80007FFFu},        // (+0.0 -> 0000, -0.0 -> 8000)
    {"below_half_mp", 0x80007FFFu, 0x00007FFFu},        // (-0.0 -> 8000, +0.0 -> 0000)
    {"nzero_psub", 0x80007FFFu, 0x00008001u},           // (-0.0 -> 8000, +least_sub -> 0001)
    {"nsub_pzero", 0x80008001u, 0x00007FFFu},           // (-least_sub -> 8001, +0.0 -> 0000)
    {"exact_sub_pm", 0x00010000u, 0x80000001u},         // (+exact_sub -> 0001, -0.0 -> 8000)
    {"exact_sub_mp", 0x80010000u, 0x00000001u},         // (-exact_sub -> 8001, +0.0 -> 0000)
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
