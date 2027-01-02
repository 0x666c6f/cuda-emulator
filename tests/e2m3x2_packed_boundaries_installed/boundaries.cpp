// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp6.h (e2m3x2) lane-order, halfway-neighbor, and saturation boundaries.
#include <cuda_fp6.h>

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

// Asymmetric (x != y) pairs of E2M3 regime halfway midpoints, ±1 ULP neighbors, and 7.5 MAXNORM saturation.
constexpr Pair32 kF32Pairs[] = {
    {0x3D800000u, 0x3D800001u},  // (0.0625 tie->0x00, 0.0625+ulp->0x01)
    {0xBD800000u, 0x3F700000u},  // (-0.0625, 0.9375 sub->norm tie->0x08)
    {0x3F6FFFFFu, 0xBF700001u},  // (0.9375-ulp, -0.9375-ulp)
    {0x3F880000u, 0x3F980000u},  // (1.0625 tie->0x08, 1.1875 tie->0x0A)
    {0xBF880000u, 0x3FF80000u},  // (-1.0625, 1.9375 tie->0x10)
    {0x40080000u, 0xC0780000u},  // (2.125 tie->0x10, -3.875 tie->0x38)
    {0x40880000u, 0xC0880001u},  // (4.25 tie->0x18, -4.25-ulp)
    {0x40E7FFFFu, 0x40E80000u},  // (7.25-ulp, 7.25 tie->0x1E)
    {0x40E80001u, 0xC0E80000u},  // (7.25+ulp, -7.25 tie->0x3E)
    {0x40EFFFFFu, 0x40F00001u},  // (7.5-ulp, 7.5+ulp sat->0x1F)
    {0xC0EFFFFFu, 0xC0F00001u},  // (-7.5+ulp, -7.5-ulp sat->0x3F)
    {0x3F700000u, 0xBF700000u},  // (+0.9375, -0.9375) exact normal-boundary ties
    {0xBF700000u, 0x3F700000u},
};

constexpr Pair64 kF64Pairs[] = {
    {0x3FB0000000000000ull, 0x3FB0000000000001ull},  // (0.0625, 0.0625+ulp)
    {0xBFB0000000000000ull, 0x3FEE000000000000ull},  // (-0.0625, 0.9375)
    {0x3FEDFFFFFFFFFFFFull, 0xBFEE000000000001ull},  // (0.9375-ulp, -0.9375-ulp)
    {0x3FF1000000000000ull, 0x3FF3000000000000ull},  // (1.0625, 1.1875)
    {0xBFF1000000000000ull, 0x3FFF000000000000ull},  // (-1.0625, 1.9375)
    {0x4001000000000000ull, 0xC00F000000000000ull},  // (2.125, -3.875)
    {0x4011000000000000ull, 0xC011000000000001ull},  // (4.25, -4.25-ulp)
    {0x401CFFFFFFFFFFFFull, 0x401D000000000000ull},  // (7.25-ulp, 7.25)
    {0x401D000000000001ull, 0xC01D000000000000ull},  // (7.25+ulp, -7.25)
    {0x401DFFFFFFFFFFFFull, 0x401E000000000001ull},  // (7.5-ulp, 7.5+ulp)
    {0xC01DFFFFFFFFFFFFull, 0xC01E000000000001ull},  // (-7.5+ulp, -7.5-ulp)
    {0x3FEE000000000000ull, 0xBFEE000000000000ull},  // (+0.9375, -0.9375) exact normal-boundary ties
    {0xBFEE000000000000ull, 0x3FEE000000000000ull},
};

constexpr Pair16 kF16Pairs[] = {
    {0x2C00u, 0x2C01u},  // (0.0625, 0.0625+ulp)
    {0xAC00u, 0x3B80u},  // (-0.0625, 0.9375)
    {0x3B7Fu, 0xBB81u},  // (0.9375-ulp, -0.9375-ulp)
    {0x3C40u, 0x3CC0u},  // (1.0625, 1.1875)
    {0xBC40u, 0x3FC0u},  // (-1.0625, 1.9375)
    {0x4040u, 0xC3C0u},  // (2.125, -3.875)
    {0x4440u, 0xC441u},  // (4.25, -4.25-ulp)
    {0x473Fu, 0x4740u},  // (7.25-ulp, 7.25)
    {0x4741u, 0xC740u},  // (7.25+ulp, -7.25)
    {0x477Fu, 0x4781u},  // (7.5-ulp, 7.5+ulp)
    {0xC77Fu, 0xC781u},  // (-7.5+ulp, -7.5-ulp)
    {0x3B80u, 0xBB80u},  // (+0.9375, -0.9375) exact normal-boundary ties
    {0xBB80u, 0x3B80u},
};

constexpr Pair16 kBf16Pairs[] = {
    {0x3D80u, 0x3D81u},  // (0.0625, 0.0625+ulp)
    {0xBD80u, 0x3F70u},  // (-0.0625, 0.9375)
    {0x3F6Fu, 0xBF71u},  // (0.9375-ulp, -0.9375-ulp)
    {0x3F88u, 0x3F98u},  // (1.0625, 1.1875)
    {0xBF88u, 0x3FF8u},  // (-1.0625, 1.9375)
    {0x4008u, 0xC078u},  // (2.125, -3.875)
    {0x4088u, 0xC089u},  // (4.25, -4.25-ulp)
    {0x40E7u, 0x40E8u},  // (7.25-ulp, 7.25)
    {0x40E9u, 0xC0E8u},  // (7.25+ulp, -7.25)
    {0x40EFu, 0x40F1u},  // (7.5-ulp, 7.5+ulp)
    {0xC0EFu, 0xC0F1u},  // (-7.5+ulp, -7.5-ulp)
    {0x3F70u, 0xBF70u},  // (+0.9375, -0.9375) exact normal-boundary ties
    {0xBF70u, 0x3F70u},
};

}  // namespace

int main() {
  for (int mi = 0; mi < 4; ++mi) {
    const auto mode = kModes[mi];
    const char* mname = kModeNames[mi];

    for (const auto p : kF32Pairs) {
      const float2 in{f32_from_bits(p.x), f32_from_bits(p.y)};
      const __nv_fp6x2_storage_t out = __nv_cvt_float2_to_fp6x2(in, __NV_E2M3, mode);
      std::printf("f32x2 %s %08x %08x %04x\n", mname, p.x, p.y, unsigned(out));
    }
    for (const auto p : kF64Pairs) {
      const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
      const __nv_fp6x2_storage_t out = __nv_cvt_double2_to_fp6x2(in, __NV_E2M3, mode);
      std::printf("f64x2 %s %016llx %016llx %04x\n", mname,
                  static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
    }
    for (const auto p : kF16Pairs) {
      const __half2_raw in{p.x, p.y};
      const __nv_fp6x2_storage_t out = __nv_cvt_halfraw2_to_fp6x2(in, __NV_E2M3, mode);
      std::printf("f16x2 %s %04x %04x %04x\n", mname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
    for (const auto p : kBf16Pairs) {
      const __nv_bfloat162_raw in{p.x, p.y};
      const __nv_fp6x2_storage_t out = __nv_cvt_bfloat16raw2_to_fp6x2(in, __NV_E2M3, mode);
      std::printf("bf16x2 %s %04x %04x %04x\n", mname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
  }

  // All 64 valid 6-bit E2M3 codes in lane x paired asymmetrically with lane y.
  for (unsigned lo = 0; lo < 64u; ++lo) {
    const unsigned hi = (lo * 17u + 33u) & 0x3Fu;
    const __nv_fp6x2_storage_t raw = static_cast<__nv_fp6x2_storage_t>(lo | (hi << 8));
    const __half2_raw h = __nv_cvt_fp6x2_to_halfraw2(raw, __NV_E2M3);
    const __nv_bfloat162_raw b = __nv_cvt_fp6x2_to_bf162raw(raw, __NV_E2M3);
    std::printf("widenx2 %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
