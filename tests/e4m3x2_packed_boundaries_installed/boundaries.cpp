// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp8.h (e4m3x2) lane-order, rounding, saturation, and special-value boundaries.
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

// Asymmetric (x != y) pairs exercising lane order, signed zeros, E4M3 subnormal/normal
// tie-to-even midpoints (2^-10, 15*2^-10, 1.0625, 1.1875, 1.9375), the 464.0 MAXNORM/NaN
// saturation cliff (448.0 = 0x7E even <-> 480.0 = 0x7F NaN), infinities, and NaNs.
constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x80000000u},  // (+0.0, -0.0)
    {0x80000000u, 0x00000000u},  // (-0.0, +0.0)
    {0x3A800000u, 0x3A800001u},  // (2^-10 tie->0x00, 2^-10 + ulp -> 0x01)
    {0xBA800000u, 0x3C700000u},  // (-2^-10 -> 0x80, 15*2^-10 tie -> 0x08)
    {0x3F880000u, 0x3F980000u},  // (1.0625 tie->0x38, 1.1875 tie->0x3A)
    {0x3FF80000u, 0xBFF80000u},  // (1.9375 tie->0x40, -1.9375 tie->0xC0)
    {0x43E00000u, 0xC3E00000u},  // (+448.0 MAXNORM, -448.0)
    {0x43E80000u, 0x43E80001u},  // (464.0 tie->0x7E, 464.0 + ulp -> 0x7F/0x7E)
    {0xC3E80000u, 0xC3E80001u},  // (-464.0 tie->0xFE, -464.0 - ulp -> 0xFF/0xFE)
    {0x43F00000u, 0xC4000000u},  // (+480.0, -512.0)
    {0x7F7FFFFFu, 0xFF7FFFFFu},  // (+FLT_MAX, -FLT_MAX)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFF800000u, 0x43E00000u},  // (-Inf, +448.0)
    {0x7FC00000u, 0xC3E80001u},  // (+qNaN, -464.0 - ulp)
    {0xFFC00000u, 0x80000000u},  // (-qNaN, -0.0)
    {0xFF800001u, 0x7F800000u},  // (-sNaN, +Inf)
    {0x3C700000u, 0xBC700000u},  // Opposite signs of the 15*2^-10 normal-boundary midpoint
    {0xBC700000u, 0x3C700000u},
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x8000000000000000ull},  // (+0.0, -0.0)
    {0x8000000000000000ull, 0x0000000000000000ull},  // (-0.0, +0.0)
    {0x3F50000000000000ull, 0x3F50000000000001ull},  // (2^-10, 2^-10 + ulp)
    {0xBF50000000000000ull, 0x3F8E000000000000ull},  // (-2^-10, 15*2^-10)
    {0x3FF1000000000000ull, 0x3FF3000000000000ull},  // (1.0625, 1.1875)
    {0x3FFF000000000000ull, 0xBFFF000000000000ull},  // (1.9375, -1.9375)
    {0x407C000000000000ull, 0xC07C000000000000ull},  // (+448.0, -448.0)
    {0x407D000000000000ull, 0x407D000000000001ull},  // (464.0, 464.0 + ulp)
    {0xC07D000000000000ull, 0xC07D000000000001ull},  // (-464.0, -464.0 - ulp)
    {0x407E000000000000ull, 0xC080000000000000ull},  // (+480.0, -512.0)
    {0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull},  // (+DBL_MAX, -DBL_MAX)
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},  // (+Inf, -Inf)
    {0x7FF8000000000000ull, 0xFFF8000000000000ull},  // (+qNaN, -qNaN sign preserved)
    {0xFFF0000000000001ull, 0x7FF0000000000000ull},  // (-sNaN, +Inf)
    {0x3F8E000000000000ull, 0xBF8E000000000000ull},  // Opposite signs of the 15*2^-10 normal-boundary midpoint
    {0xBF8E000000000000ull, 0x3F8E000000000000ull},
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x1400u, 0x1401u},  // (2^-10, 2^-10 + ulp)
    {0x9400u, 0x2380u},  // (-2^-10, 15*2^-10)
    {0x3C40u, 0x3CC0u},  // (1.0625, 1.1875)
    {0x3FC0u, 0xBFC0u},  // (1.9375, -1.9375)
    {0x5F00u, 0xDF00u},  // (+448.0, -448.0)
    {0x5F40u, 0x5F41u},  // (464.0, 464.0 + ulp)
    {0xDF40u, 0xDF41u},  // (-464.0, -464.0 - ulp)
    {0x5F80u, 0xE000u},  // (+480.0, -512.0)
    {0x7C00u, 0xFC00u},  // (+Inf, -Inf)
    {0x7E00u, 0xDF41u},  // (+qNaN, -464.0 - ulp)
    {0xFE00u, 0x8000u},  // (-qNaN, -0.0)
    {0xFC01u, 0x7C00u},  // (-sNaN, +Inf)
    {0x2380u, 0xA380u},  // Opposite signs of the 15*2^-10 normal-boundary midpoint
    {0xA380u, 0x2380u},
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x3A80u, 0x3A81u},  // (2^-10, 2^-10 + ulp)
    {0xBA80u, 0x3C70u},  // (-2^-10, 15*2^-10)
    {0x3F88u, 0x3F98u},  // (1.0625, 1.1875)
    {0x3FF8u, 0xBFF8u},  // (1.9375, -1.9375)
    {0x43E0u, 0xC3E0u},  // (+448.0, -448.0)
    {0x43E8u, 0x43E9u},  // (464.0, 464.0 + ulp)
    {0xC3E8u, 0xC3E9u},  // (-464.0, -464.0 - ulp)
    {0x43F0u, 0xC400u},  // (+480.0, -512.0)
    {0x7F7Fu, 0xFF7Fu},  // (+BF16_MAX, -BF16_MAX)
    {0x7F80u, 0xFF80u},  // (+Inf, -Inf)
    {0x7FC0u, 0xC3E9u},  // (+qNaN, -464.0 - ulp)
    {0xFFC0u, 0x8000u},  // (-qNaN, -0.0)
    {0xFF81u, 0x7F80u},  // (-sNaN, +Inf)
    {0x3C70u, 0xBC70u},  // Opposite signs of the 15*2^-10 normal-boundary midpoint
    {0xBC70u, 0x3C70u},
};

constexpr uint16_t kSpecialPacked[] = {
    0x8000u,  // lo=+0.0, hi=-0.0
    0x0080u,  // lo=-0.0, hi=+0.0
    0xFE7Eu,  // lo=+448.0, hi=-448.0
    0x7EFEu,  // lo=-448.0, hi=+448.0
    0xFF7Fu,  // lo=+NaN, hi=-NaN
    0x7FFFu,  // lo=-NaN, hi=+NaN
    0x0807u,  // lo=max subnormal, hi=min normal
    0x0708u,  // lo=min normal, hi=max subnormal
};

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];

    for (const auto p : kF32Pairs) {
      const float2 in{f32_from_bits(p.x), f32_from_bits(p.y)};
      const __nv_fp8x2_storage_t out = __nv_cvt_float2_to_fp8x2(in, sat, __NV_E4M3);
      std::printf("f32x2 %s %08x %08x %04x\n", sname, p.x, p.y, unsigned(out));
    }
    for (const auto p : kF64Pairs) {
      const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
      const __nv_fp8x2_storage_t out = __nv_cvt_double2_to_fp8x2(in, sat, __NV_E4M3);
      std::printf("f64x2 %s %016llx %016llx %04x\n", sname,
                  static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
    }
    for (const auto p : kF16Pairs) {
      const __half2_raw in{p.x, p.y};
      const __nv_fp8x2_storage_t out = __nv_cvt_halfraw2_to_fp8x2(in, sat, __NV_E4M3);
      std::printf("f16x2 %s %04x %04x %04x\n", sname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
    for (const auto p : kBf16Pairs) {
      const __nv_bfloat162_raw in{p.x, p.y};
      const __nv_fp8x2_storage_t out = __nv_cvt_bfloat16raw2_to_fp8x2(in, sat, __NV_E4M3);
      std::printf("bf16x2 %s %04x %04x %04x\n", sname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
  }

  // All 256 codes in lane x paired asymmetrically with lane y, plus explicit special pairs.
  for (unsigned lo = 0; lo < 256u; ++lo) {
    const unsigned hi = (lo * 37u + 91u) & 0xFFu;
    const __nv_fp8x2_storage_t raw = static_cast<__nv_fp8x2_storage_t>(lo | (hi << 8));
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    const __nv_bfloat162_raw b = __nv_cvt_fp8x2_to_bf162raw(raw, __NV_E4M3);
    std::printf("widenx2 %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  for (uint16_t raw : kSpecialPacked) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    const __nv_bfloat162_raw b = __nv_cvt_fp8x2_to_bf162raw(raw, __NV_E4M3);
    std::printf("widenx2_sp %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
