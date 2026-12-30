// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp6.h (e3m2x2) lane-order, halfway-neighbor, and saturation boundaries.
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

// Asymmetric (x != y) pairs of E3M2 regime halfway midpoints, ±1 ULP neighbors, and 28.0 MAXNORM saturation.
constexpr Pair32 kF32Pairs[] = {
    {0x3D000000u, 0x3D000001u},  // (0.03125 tie->0x00, 0.03125+ulp->0x01)
    {0xBD000000u, 0x3E600000u},  // (-0.03125, 0.21875 sub->norm tie->0x04)
    {0x3E5FFFFFu, 0xBE600001u},  // (0.21875-ulp, -0.21875-ulp)
    {0x3E900000u, 0x3F100000u},  // (0.28125 tie->0x04, 0.5625 tie->0x08)
    {0xBF900000u, 0x3FF00000u},  // (-1.125 tie->0x2C, 1.875 tie->0x10)
    {0x40700000u, 0xC0F00000u},  // (3.75 tie->0x14, -7.5 tie->0x38)
    {0x41700000u, 0xC1700001u},  // (15.0 tie->0x1C, -15.0-ulp)
    {0x41CFFFFFu, 0x41D00000u},  // (26.0-ulp, 26.0 tie->0x1E)
    {0x41D00001u, 0xC1D00000u},  // (26.0+ulp, -26.0 tie->0x3E)
    {0x41DFFFFFu, 0x41E00001u},  // (28.0-ulp, 28.0+ulp sat->0x1F)
    {0xC1DFFFFFu, 0xC1E00001u},  // (-28.0+ulp, -28.0-ulp sat->0x3F)
};

constexpr Pair64 kF64Pairs[] = {
    {0x3FA0000000000000ull, 0x3FA0000000000001ull},  // (0.03125, 0.03125+ulp)
    {0xBFA0000000000000ull, 0x3FCC000000000000ull},  // (-0.03125, 0.21875)
    {0x3FCBFFFFFFFFFFFFull, 0xBFCC000000000001ull},  // (0.21875-ulp, -0.21875-ulp)
    {0x3FD2000000000000ull, 0x3FE2000000000000ull},  // (0.28125, 0.5625)
    {0xBFF2000000000000ull, 0x3FFE000000000000ull},  // (-1.125, 1.875)
    {0x400E000000000000ull, 0xC01E000000000000ull},  // (3.75, -7.5)
    {0x402E000000000000ull, 0xC02E000000000001ull},  // (15.0, -15.0-ulp)
    {0x4039FFFFFFFFFFFFull, 0x403A000000000000ull},  // (26.0-ulp, 26.0)
    {0x403A000000000001ull, 0xC03A000000000000ull},  // (26.0+ulp, -26.0)
    {0x403BFFFFFFFFFFFFull, 0x403C000000000001ull},  // (28.0-ulp, 28.0+ulp)
    {0xC03BFFFFFFFFFFFFull, 0xC03C000000000001ull},  // (-28.0+ulp, -28.0-ulp)
};

constexpr Pair16 kF16Pairs[] = {
    {0x2800u, 0x2801u},  // (0.03125, 0.03125+ulp)
    {0xA800u, 0x3300u},  // (-0.03125, 0.21875)
    {0x32FFu, 0xB301u},  // (0.21875-ulp, -0.21875-ulp)
    {0x3480u, 0x3880u},  // (0.28125, 0.5625)
    {0xBC80u, 0x3F80u},  // (-1.125, 1.875)
    {0x4380u, 0xC780u},  // (3.75, -7.5)
    {0x4B80u, 0xCB81u},  // (15.0, -15.0-ulp)
    {0x4E7Fu, 0x4E80u},  // (26.0-ulp, 26.0)
    {0x4E81u, 0xCE80u},  // (26.0+ulp, -26.0)
    {0x4EFFu, 0x4F01u},  // (28.0-ulp, 28.0+ulp)
    {0xCEFFu, 0xCF01u},  // (-28.0+ulp, -28.0-ulp)
};

constexpr Pair16 kBf16Pairs[] = {
    {0x3D00u, 0x3D01u},  // (0.03125, 0.03125+ulp)
    {0xBD00u, 0x3E60u},  // (-0.03125, 0.21875)
    {0x3E5Fu, 0xBE61u},  // (0.21875-ulp, -0.21875-ulp)
    {0x3E90u, 0x3F10u},  // (0.28125, 0.5625)
    {0xBF90u, 0x3FF0u},  // (-1.125, 1.875)
    {0x4070u, 0xC0F0u},  // (3.75, -7.5)
    {0x4170u, 0xC171u},  // (15.0, -15.0-ulp)
    {0x41CFu, 0x41D0u},  // (26.0-ulp, 26.0)
    {0x41D1u, 0xC1D0u},  // (26.0+ulp, -26.0)
    {0x41DFu, 0x41E1u},  // (28.0-ulp, 28.0+ulp)
    {0xC1DFu, 0xC1E1u},  // (-28.0+ulp, -28.0-ulp)
};

}  // namespace

int main() {
  for (int mi = 0; mi < 4; ++mi) {
    const auto mode = kModes[mi];
    const char* mname = kModeNames[mi];

    for (const auto p : kF32Pairs) {
      const float2 in{f32_from_bits(p.x), f32_from_bits(p.y)};
      const __nv_fp6x2_storage_t out = __nv_cvt_float2_to_fp6x2(in, __NV_E3M2, mode);
      std::printf("f32x2 %s %08x %08x %04x\n", mname, p.x, p.y, unsigned(out));
    }
    for (const auto p : kF64Pairs) {
      const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
      const __nv_fp6x2_storage_t out = __nv_cvt_double2_to_fp6x2(in, __NV_E3M2, mode);
      std::printf("f64x2 %s %016llx %016llx %04x\n", mname,
                  static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
    }
    for (const auto p : kF16Pairs) {
      const __half2_raw in{p.x, p.y};
      const __nv_fp6x2_storage_t out = __nv_cvt_halfraw2_to_fp6x2(in, __NV_E3M2, mode);
      std::printf("f16x2 %s %04x %04x %04x\n", mname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
    for (const auto p : kBf16Pairs) {
      const __nv_bfloat162_raw in{p.x, p.y};
      const __nv_fp6x2_storage_t out = __nv_cvt_bfloat16raw2_to_fp6x2(in, __NV_E3M2, mode);
      std::printf("bf16x2 %s %04x %04x %04x\n", mname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
  }

  // All 64 valid 6-bit E3M2 codes in lane x paired asymmetrically with lane y.
  for (unsigned lo = 0; lo < 64u; ++lo) {
    const unsigned hi = (lo * 17u + 33u) & 0x3Fu;
    const __nv_fp6x2_storage_t raw = static_cast<__nv_fp6x2_storage_t>(lo | (hi << 8));
    const __half2_raw h = __nv_cvt_fp6x2_to_halfraw2(raw, __NV_E3M2);
    const __nv_bfloat162_raw b = __nv_cvt_fp6x2_to_bf162raw(raw, __NV_E3M2);
    std::printf("widenx2 %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
