// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp8.h (e8m0x2) lane-order, rounding, saturation, and special-value boundaries.
#include <cuda_fp8.h>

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

constexpr __nv_saturation_t kSats[2] = {__NV_NOSAT, __NV_SATFINITE};
constexpr const char* kSatNames[2] = {"nosat", "sat"};
constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

// Asymmetric (x != y) pairs covering lane order, lower subnormal/midpoint boundaries,
// normal midpoints, upper saturation boundaries, infinities, and signed qNaN/sNaN payloads.
constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x00400000u},  // (+0.0, 2^-127)
    {0x80000000u, 0x00600000u},  // (-0.0, 3*2^-128)
    {0x00400000u, 0x00400001u},  // (2^-127, 2^-127 + ulp)
    {0x005FFFFFu, 0x00600000u},  // (3*2^-128 - ulp, 3*2^-128)
    {0x00800000u, 0x80000001u},  // (2^-126, -min_sub)
    {0x3F800000u, 0x3F800001u},  // (1.0, 1.0 + ulp)
    {0x3FBFFFFFu, 0x3FC00000u},  // (1.5 - ulp, 1.5)
    {0xBFC00000u, 0x40000000u},  // (-1.5, 2.0)
    {0x7F000000u, 0x7F000001u},  // (2^127, 2^127 + ulp)
    {0x7F3FFFFFu, 0x7F400000u},  // (1.5*2^127 - ulp, 1.5*2^127)
    {0x7F000000u, 0xFF7FFFFFu},  // (2^127, -FLT_MAX)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFF800000u, 0x3F800000u},  // (-Inf, 1.0)
    {0x7FC00000u, 0x7F000000u},  // (+qNaN, 2^127)
    {0xFFC00000u, 0x00000000u},  // (-qNaN, +0.0)
    {0x7FC12345u, 0xFF800000u},  // (+qNaN payload, -Inf)
    {0xFF800001u, 0x00400000u},  // (-sNaN, 2^-127)
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x3800000000000000ull},  // (+0.0, 2^-127)
    {0x8000000000000000ull, 0x3808000000000000ull},  // (-0.0, 3*2^-128)
    {0x37F0000000000000ull, 0x3800000000000001ull},  // (2^-128, 2^-127 + ulp)
    {0x3807FFFFFFFFFFFFull, 0x3808000000000000ull},  // (3*2^-128 - ulp, 3*2^-128)
    {0x3FF0000000000000ull, 0x3FF0000000000001ull},  // (1.0, 1.0 + ulp)
    {0x3FF7FFFFFFFFFFFFull, 0x3FF8000000000000ull},  // (1.5 - ulp, 1.5)
    {0x47E0000000000000ull, 0x47E0000000000001ull},  // (2^127, 2^127 + ulp)
    {0x47E8000000000000ull, 0x47F0000000000000ull},  // (1.5*2^127, 2^128)
    {0x47E0000000000000ull, 0xFFEFFFFFFFFFFFFFull},  // (2^127, -DBL_MAX)
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},  // (+Inf, -Inf)
    {0xFFF0000000000000ull, 0x3FF0000000000000ull},  // (-Inf, 1.0)
    {0x7FF8000000000000ull, 0x47E0000000000000ull},  // (+qNaN, 2^127)
    {0xFFF8000000000000ull, 0x0000000000000000ull},  // (-qNaN, +0.0)
    {0x7FF8000000000001ull, 0xFFF0000000000000ull},  // (+qNaN payload, -Inf)
    {0xFFF0000000000001ull, 0x3800000000000000ull},  // (-sNaN, 2^-127)
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x0040u},  // (+0.0, 2^-127)
    {0x8000u, 0x0060u},  // (-0.0, 3*2^-128)
    {0x0040u, 0x0041u},  // (2^-127, 2^-127 + ulp)
    {0x005Fu, 0x0060u},  // (3*2^-128 - ulp, 3*2^-128)
    {0x0080u, 0x8001u},  // (2^-126, -min_sub)
    {0x3F80u, 0x3F81u},  // (1.0, 1.0 + ulp)
    {0x3FBFu, 0x3FC0u},  // (1.5 - ulp, 1.5)
    {0xBFC0u, 0x4000u},  // (-1.5, 2.0)
    {0x7F00u, 0x7F01u},  // (2^127, 2^127 + ulp)
    {0x7F3Fu, 0x7F40u},  // (1.5*2^127 - ulp, 1.5*2^127)
    {0x7F00u, 0xFF7Fu},  // (2^127, -BF16_MAX)
    {0x7F80u, 0xFF80u},  // (+Inf, -Inf)
    {0xFF80u, 0x3F80u},  // (-Inf, 1.0)
    {0x7FC0u, 0x7F00u},  // (+qNaN, 2^127)
    {0xFFC0u, 0x0000u},  // (-qNaN, +0.0)
    {0x7FC5u, 0xFF80u},  // (+qNaN payload, -Inf)
    {0xFF81u, 0x0040u},  // (-sNaN, 2^-127)
};

constexpr uint16_t kSpecialPacked[] = {
    0xFF00u,  // lo=0x00 (2^-127), hi=0xFF (NaN)
    0x00FFu,  // lo=0xFF (NaN), hi=0x00 (2^-127)
    0x0100u,  // lo=0x00, hi=0x01
    0x0001u,  // lo=0x01, hi=0x00
    0xFFFEu,  // lo=0xFE (2^127), hi=0xFF (NaN)
    0xFEFFu,  // lo=0xFF (NaN), hi=0xFE (2^127)
    0xFE7Fu,  // lo=0x7F (1.0), hi=0xFE (2^127)
    0x7FFEu,  // lo=0xFE (2^127), hi=0x7F (1.0)
};

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];
    for (int mi = 0; mi < 4; ++mi) {
      const auto mode = kModes[mi];
      const char* mname = kModeNames[mi];

      for (const auto p : kF32Pairs) {
        const float2 in{f32_from_bits(p.x), f32_from_bits(p.y)};
        const __nv_fp8x2_storage_t out = __nv_cvt_float2_to_e8m0x2(in, sat, mode);
        std::printf("f32x2 %s %s %08x %08x %04x\n", sname, mname, p.x, p.y, unsigned(out));
      }
      for (const auto p : kF64Pairs) {
        const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
        const __nv_fp8x2_storage_t out = __nv_cvt_double2_to_e8m0x2(in, sat, mode);
        std::printf("f64x2 %s %s %016llx %016llx %04x\n", sname, mname,
                    static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
      }
      for (const auto p : kBf16Pairs) {
        const __nv_bfloat162_raw in{p.x, p.y};
        const __nv_fp8x2_storage_t out = __nv_cvt_bfloat162raw_to_e8m0x2(in, sat, mode);
        std::printf("bf16x2 %s %s %04x %04x %04x\n", sname, mname, unsigned(p.x), unsigned(p.y), unsigned(out));
      }
    }
  }

  // All 256 codes in lane x paired asymmetrically with lane y, plus explicit special pairs.
  for (unsigned lo = 0; lo < 256u; ++lo) {
    const unsigned hi = (lo * 37u + 91u) & 0xFFu;
    const __nv_fp8x2_storage_t raw = static_cast<__nv_fp8x2_storage_t>(lo | (hi << 8));
    const __nv_bfloat162_raw b = __nv_cvt_e8m0x2_to_bf162raw(raw);
    std::printf("widenx2 %04x %04x %04x\n", unsigned(raw), unsigned(b.x), unsigned(b.y));
  }
  for (uint16_t raw : kSpecialPacked) {
    const __nv_bfloat162_raw b = __nv_cvt_e8m0x2_to_bf162raw(raw);
    std::printf("widenx2_sp %04x %04x %04x\n", unsigned(raw), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
