// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp4.h (e2m1x2) asymmetric halfway-neighbor and saturation boundaries.
#include <cuda_fp4.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

float f32_from_bits(uint32_t b) {
  float v;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

double f64_from_bits(uint64_t b) {
  double v;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

struct Pair32 { uint32_t x, y; };
struct Pair64 { uint64_t x, y; };
struct Pair16 { uint16_t x, y; };

constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

// Asymmetric (x != y) pairs covering all 7 E2M1 halfway midpoints (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
// with ±1 ULP neighbors in both signs, plus the 6.0 MAXNORM saturation boundary.
constexpr Pair32 kF32Pairs[] = {
    {0x3E7FFFFFu, 0x3E800000u},  // (0.25-ulp, 0.25 tie->0x0)
    {0x3E800001u, 0xBE800000u},  // (0.25+ulp->0x1, -0.25 tie->0x8)
    {0x3F3FFFFFu, 0x3F400000u},  // (0.75-ulp, 0.75 tie->0x2)
    {0x3F400001u, 0xBF400000u},  // (0.75+ulp, -0.75 tie->0xA)
    {0x3F9FFFFFu, 0x3FA00000u},  // (1.25-ulp, 1.25 tie->0x2)
    {0x3FA00001u, 0xBFA00000u},  // (1.25+ulp, -1.25 tie->0xA)
    {0x3FDFFFFFu, 0x3FE00000u},  // (1.75-ulp, 1.75 tie->0x4)
    {0x3FE00001u, 0xBFE00000u},  // (1.75+ulp, -1.75 tie->0xC)
    {0x401FFFFFu, 0x40200000u},  // (2.5-ulp, 2.5 tie->0x4)
    {0x40200001u, 0xC0200000u},  // (2.5+ulp, -2.5 tie->0xC)
    {0x405FFFFFu, 0x40600000u},  // (3.5-ulp, 3.5 tie->0x6)
    {0x40600001u, 0xC0600000u},  // (3.5+ulp, -3.5 tie->0xE)
    {0x409FFFFFu, 0x40A00000u},  // (5.0-ulp, 5.0 tie->0x6)
    {0x40A00001u, 0xC0A00000u},  // (5.0+ulp, -5.0 tie->0xE)
    {0x40BFFFFFu, 0x40C00001u},  // (6.0-ulp, 6.0+ulp sat->0x7)
    {0xC0BFFFFFu, 0xC0C00001u},  // (-6.0+ulp, -6.0-ulp sat->0xF)
};

constexpr Pair64 kF64Pairs[] = {
    {0x3FCFFFFFFFFFFFFFull, 0x3FD0000000000000ull},  // (0.25-ulp, 0.25)
    {0x3FD0000000000001ull, 0xBFD0000000000000ull},  // (0.25+ulp, -0.25)
    {0x3FE7FFFFFFFFFFFFull, 0x3FE8000000000000ull},  // (0.75-ulp, 0.75)
    {0x3FE8000000000001ull, 0xBFE8000000000000ull},  // (0.75+ulp, -0.75)
    {0x3FF3FFFFFFFFFFFFull, 0x3FF4000000000000ull},  // (1.25-ulp, 1.25)
    {0x3FF4000000000001ull, 0xBFF4000000000000ull},  // (1.25+ulp, -1.25)
    {0x3FFBFFFFFFFFFFFFull, 0x3FFC000000000000ull},  // (1.75-ulp, 1.75)
    {0x3FFC000000000001ull, 0xBFFC000000000000ull},  // (1.75+ulp, -1.75)
    {0x4003FFFFFFFFFFFFull, 0x4004000000000000ull},  // (2.5-ulp, 2.5)
    {0x4004000000000001ull, 0xC004000000000000ull},  // (2.5+ulp, -2.5)
    {0x400BFFFFFFFFFFFFull, 0x400C000000000000ull},  // (3.5-ulp, 3.5)
    {0x400C000000000001ull, 0xC00C000000000000ull},  // (3.5+ulp, -3.5)
    {0x4013FFFFFFFFFFFFull, 0x4014000000000000ull},  // (5.0-ulp, 5.0)
    {0x4014000000000001ull, 0xC014000000000000ull},  // (5.0+ulp, -5.0)
    {0x4017FFFFFFFFFFFFull, 0x4018000000000001ull},  // (6.0-ulp, 6.0+ulp)
    {0xC017FFFFFFFFFFFFull, 0xC018000000000001ull},  // (-6.0+ulp, -6.0-ulp)
};

constexpr Pair16 kF16Pairs[] = {
    {0x33FFu, 0x3400u},  // (0.25-ulp, 0.25)
    {0x3401u, 0xB400u},  // (0.25+ulp, -0.25)
    {0x39FFu, 0x3A00u},  // (0.75-ulp, 0.75)
    {0x3A01u, 0xBA00u},  // (0.75+ulp, -0.75)
    {0x3CFFu, 0x3D00u},  // (1.25-ulp, 1.25)
    {0x3D01u, 0xBD00u},  // (1.25+ulp, -1.25)
    {0x3EFFu, 0x3F00u},  // (1.75-ulp, 1.75)
    {0x3F01u, 0xBF00u},  // (1.75+ulp, -1.75)
    {0x40FFu, 0x4100u},  // (2.5-ulp, 2.5)
    {0x4101u, 0xC100u},  // (2.5+ulp, -2.5)
    {0x42FFu, 0x4300u},  // (3.5-ulp, 3.5)
    {0x4301u, 0xC300u},  // (3.5+ulp, -3.5)
    {0x44FFu, 0x4500u},  // (5.0-ulp, 5.0)
    {0x4501u, 0xC500u},  // (5.0+ulp, -5.0)
    {0x45FFu, 0x4601u},  // (6.0-ulp, 6.0+ulp)
    {0xC5FFu, 0xC601u},  // (-6.0+ulp, -6.0-ulp)
};

constexpr Pair16 kBf16Pairs[] = {
    {0x3E7Fu, 0x3E80u},  // (0.25-ulp, 0.25)
    {0x3E81u, 0xBE80u},  // (0.25+ulp, -0.25)
    {0x3F3Fu, 0x3F40u},  // (0.75-ulp, 0.75)
    {0x3F41u, 0xBF40u},  // (0.75+ulp, -0.75)
    {0x3F9Fu, 0x3FA0u},  // (1.25-ulp, 1.25)
    {0x3FA1u, 0xBFA0u},  // (1.25+ulp, -1.25)
    {0x3FDFu, 0x3FE0u},  // (1.75-ulp, 1.75)
    {0x3FE1u, 0xBFE0u},  // (1.75+ulp, -1.75)
    {0x401Fu, 0x4020u},  // (2.5-ulp, 2.5)
    {0x4021u, 0xC020u},  // (2.5+ulp, -2.5)
    {0x405Fu, 0x4060u},  // (3.5-ulp, 3.5)
    {0x4061u, 0xC060u},  // (3.5+ulp, -3.5)
    {0x409Fu, 0x40A0u},  // (5.0-ulp, 5.0)
    {0x40A1u, 0xC0A0u},  // (5.0+ulp, -5.0)
    {0x40BFu, 0x40C1u},  // (6.0-ulp, 6.0+ulp)
    {0xC0BFu, 0xC0C1u},  // (-6.0+ulp, -6.0-ulp)
};

}  // namespace

int main() {
  for (int mi = 0; mi < 4; ++mi) {
    const auto mode = kModes[mi];
    const char* mname = kModeNames[mi];

    for (const auto p : kF32Pairs) {
      const float2 in{f32_from_bits(p.x), f32_from_bits(p.y)};
      const __nv_fp4x2_storage_t out = __nv_cvt_float2_to_fp4x2(in, __NV_E2M1, mode);
      std::printf("f32x2 %s %08x %08x %02x\n", mname, p.x, p.y, unsigned(out));
    }
    for (const auto p : kF64Pairs) {
      const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
      const __nv_fp4x2_storage_t out = __nv_cvt_double2_to_fp4x2(in, __NV_E2M1, mode);
      std::printf("f64x2 %s %016llx %016llx %02x\n", mname,
                  static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
    }
    for (const auto p : kF16Pairs) {
      const __half2_raw in{p.x, p.y};
      const __nv_fp4x2_storage_t out = __nv_cvt_halfraw2_to_fp4x2(in, __NV_E2M1, mode);
      std::printf("f16x2 %s %04x %04x %02x\n", mname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
    for (const auto p : kBf16Pairs) {
      const __nv_bfloat162_raw in{p.x, p.y};
      const __nv_fp4x2_storage_t out = __nv_cvt_bfloat16raw2_to_fp4x2(in, __NV_E2M1, mode);
      std::printf("bf16x2 %s %04x %04x %02x\n", mname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
  }

  // Exhaustive widening over all 256 possible packed E2M1x2 bytes.
  for (unsigned raw = 0; raw < 256u; ++raw) {
    const __nv_fp4x2_storage_t byte = static_cast<__nv_fp4x2_storage_t>(raw);
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    const __nv_bfloat162_raw b = __nv_cvt_fp4x2_to_bf162raw(byte, __NV_E2M1);
    std::printf("widenx2 %02x %04x %04x %04x %04x\n", raw,
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
