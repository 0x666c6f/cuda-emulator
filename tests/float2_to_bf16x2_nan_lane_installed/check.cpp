// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for float2 -> packed BF16x2 (__float22bfloat162_rn, __floats2bfloat162_rn)
// across asymmetric NaN and finite/zero/infinity lane pairs.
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
  const __nv_bfloat16 lx = __low2bfloat16(v);
  const __nv_bfloat16 hy = __high2bfloat16(v);
  const __nv_bfloat162 np = __hisnan2(v);
  std::printf("%s %s %02x%02x%02x%02x %08x %04x %04x %d %d %04x %04x\n",
              tag, name,
              unsigned(b[0]), unsigned(b[1]), unsigned(b[2]), unsigned(b[3]),
              w,
              unsigned(__bfloat16_as_ushort(lx)), unsigned(__bfloat16_as_ushort(hy)),
              __hisnan(lx) ? 1 : 0, __hisnan(hy) ? 1 : 0,
              unsigned(__bfloat16_as_ushort(__low2bfloat16(np))),
              unsigned(__bfloat16_as_ushort(__high2bfloat16(np))));
}

struct Case {
  const char* name;
  uint32_t x;
  uint32_t y;
};

constexpr Case kCases[] = {
    {"qnan_one", 0x7FC00000u, 0x3F800000u},        // (+qNaN, +1.0)
    {"one_qnan", 0x3F800000u, 0x7FC00000u},        // (+1.0, +qNaN)
    {"nqnan_m2p5", 0xFFC00001u, 0xC0200000u},      // (-qNaN, -2.5)
    {"m2p5_nqnan", 0xC0200000u, 0xFFC00001u},      // (-2.5, -qNaN)
    {"snan_nz", 0x7F800001u, 0x80000000u},         // (+sNaN, -0.0)
    {"pz_nsnan", 0x00000000u, 0xFF800001u},        // (+0.0, -sNaN)
    {"all1_maxfin", 0xFFFFFFFFu, 0x7F7F0000u},     // (-qNaN all-1s, +max_finite)
    {"nmax_all1", 0xFF7F0000u, 0xFFFFFFFFu},       // (-max_finite, -qNaN all-1s)
    {"qnan_ninf", 0x7FC00000u, 0xFF800000u},       // (+qNaN, -Inf)
    {"pinf_snan", 0x7F800000u, 0x7F800001u},       // (+Inf, +sNaN)
    {"both_nan", 0x7F800001u, 0xFFC00001u},        // (+sNaN, -qNaN)
    {"fin_pair", 0x3F800000u, 0xBF800000u},        // (+1.0, -1.0)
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
