// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp8.h (e5m2x2) lane-order, rounding, saturation, and special-value boundaries.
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

// Asymmetric (x != y) pairs exercising lane order, signed zeros, E5M2 subnormal/normal
// tie-to-even midpoints (2^-17, 7*2^-17, 1.125, 1.375, 1.875), the 61440.0 MAXNORM/Inf
// saturation cliff (57344.0 = 0x7B odd <-> 65536.0 = 0x7C Inf), infinities, and NaNs.
constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x80000000u},  // (+0.0, -0.0)
    {0x80000000u, 0x00000000u},  // (-0.0, +0.0)
    {0x37000000u, 0x37000001u},  // (2^-17 tie->0x00, 2^-17 + ulp -> 0x01)
    {0xB7000000u, 0x37E00000u},  // (-2^-17 -> 0x80, 7*2^-17 tie -> 0x04)
    {0x3F900000u, 0x3FB00000u},  // (1.125 tie->0x3C, 1.375 tie->0x3E)
    {0x3FF00000u, 0xBFF00000u},  // (1.875 tie->0x40, -1.875 tie->0xC0)
    {0x47600000u, 0xC7600000u},  // (+57344.0 MAXNORM, -57344.0)
    {0x476FFFFFu, 0x47700000u},  // (61440.0 - ulp -> 0x7B, 61440.0 cliff -> 0x7C/0x7B)
    {0xC76FFFFFu, 0xC7700000u},  // (-61440.0 + ulp -> 0xFB, -61440.0 cliff -> 0xFC/0xFB)
    {0x47700001u, 0xC7800000u},  // (61440.0 + ulp, -65536.0)
    {0x7F7FFFFFu, 0xFF7FFFFFu},  // (+FLT_MAX, -FLT_MAX)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFF800000u, 0x47600000u},  // (-Inf, +57344.0)
    {0x7FC00000u, 0xC7700000u},  // (+qNaN, -61440.0)
    {0xFFC00000u, 0x80000000u},  // (-qNaN, -0.0)
    {0xFF800001u, 0x7F800000u},  // (-sNaN, +Inf)
    {0x38600000u, 0xB8600000u},  // Opposite signs of the 7*2^-17 normal-boundary midpoint
    {0xB8600000u, 0x38600000u},
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x8000000000000000ull},  // (+0.0, -0.0)
    {0x8000000000000000ull, 0x0000000000000000ull},  // (-0.0, +0.0)
    {0x3EE0000000000000ull, 0x3EE0000000000001ull},  // (2^-17, 2^-17 + ulp)
    {0xBEE0000000000000ull, 0x3EFC000000000000ull},  // (-2^-17, 7*2^-17)
    {0x3FF2000000000000ull, 0x3FF6000000000000ull},  // (1.125, 1.375)
    {0x3FFE000000000000ull, 0xBFFE000000000000ull},  // (1.875, -1.875)
    {0x40EC000000000000ull, 0xC0EC000000000000ull},  // (+57344.0, -57344.0)
    {0x40EDFFFFFFFFFFFFull, 0x40EE000000000000ull},  // (61440.0 - ulp, 61440.0 cliff)
    {0xC0EDFFFFFFFFFFFFull, 0xC0EE000000000000ull},  // (-61440.0 + ulp, -61440.0 cliff)
    {0x40EE000000000001ull, 0xC0F0000000000000ull},  // (61440.0 + ulp, -65536.0)
    {0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull},  // (+DBL_MAX, -DBL_MAX)
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},  // (+Inf, -Inf)
    {0x7FF8000000000000ull, 0xFFF8000000000000ull},  // (+qNaN bit50=0, -qNaN bit50=0)
    {0x7FFC000000000000ull, 0xFFFC000000000000ull},  // (+qNaN bit50=1, -qNaN bit50=1)
    {0xFFF0000000000001ull, 0x7FF0000000000000ull},  // (-sNaN, +Inf)
    {0x3F0C000000000000ull, 0xBF0C000000000000ull},  // Opposite signs of the 7*2^-17 normal-boundary midpoint
    {0xBF0C000000000000ull, 0x3F0C000000000000ull},
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x0080u, 0x0081u},  // (2^-17, 2^-17 + ulp)
    {0x8080u, 0x0380u},  // (-2^-17, 7*2^-17)
    {0x3C80u, 0x3D80u},  // (1.125, 1.375)
    {0x3F80u, 0xBF80u},  // (1.875, -1.875)
    {0x7B00u, 0xFB00u},  // (+57344.0, -57344.0)
    {0x7B7Fu, 0x7B80u},  // (61440.0 - ulp, 61440.0 cliff)
    {0xFB7Fu, 0xFB80u},  // (-61440.0 + ulp, -61440.0 cliff)
    {0x7B81u, 0xFBFFu},  // (61440.0 + ulp, -HALF_MAX)
    {0x7C00u, 0xFC00u},  // (+Inf, -Inf)
    {0x7E00u, 0xFB80u},  // (+qNaN, -61440.0)
    {0xFE00u, 0x8000u},  // (-qNaN, -0.0)
    {0xFC01u, 0x7C00u},  // (-sNaN, +Inf)
    {0x0380u, 0x8380u},  // Opposite signs of the 7*2^-17 normal-boundary midpoint
    {0x8380u, 0x0380u},
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x3700u, 0x3701u},  // (2^-17, 2^-17 + ulp)
    {0xB700u, 0x37E0u},  // (-2^-17, 7*2^-17)
    {0x3F90u, 0x3FB0u},  // (1.125, 1.375)
    {0x3FF0u, 0xBFF0u},  // (1.875, -1.875)
    {0x4760u, 0xC760u},  // (+57344.0, -57344.0)
    {0x476Fu, 0x4770u},  // (61440.0 - ulp, 61440.0 cliff)
    {0xC76Fu, 0xC770u},  // (-61440.0 + ulp, -61440.0 cliff)
    {0x4771u, 0xC780u},  // (61440.0 + ulp, -65536.0)
    {0x7F7Fu, 0xFF7Fu},  // (+BF16_MAX, -BF16_MAX)
    {0x7F80u, 0xFF80u},  // (+Inf, -Inf)
    {0x7FC0u, 0xC770u},  // (+qNaN, -61440.0)
    {0xFFC0u, 0x8000u},  // (-qNaN, -0.0)
    {0xFF81u, 0x7F80u},  // (-sNaN, +Inf)
    {0x3860u, 0xB860u},  // Opposite signs of the 7*2^-17 normal-boundary midpoint
    {0xB860u, 0x3860u},
};

constexpr uint16_t kSpecialPacked[] = {
    0x8000u,  // lo=+0.0, hi=-0.0
    0x0080u,  // lo=-0.0, hi=+0.0
    0xFC7Cu,  // lo=+Inf, hi=-Inf
    0x7CFCu,  // lo=-Inf, hi=+Inf
    0xFB7Bu,  // lo=+57344.0, hi=-57344.0
    0x7BFBu,  // lo=-57344.0, hi=+57344.0
    0xFF7Du,  // lo=+NaN(0x7D), hi=-NaN(0xFF)
    0x7DFFu,  // lo=-NaN(0xFF), hi=+NaN(0x7D)
};

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];

    for (const auto p : kF32Pairs) {
      const float2 in{f32_from_bits(p.x), f32_from_bits(p.y)};
      const __nv_fp8x2_storage_t out = __nv_cvt_float2_to_fp8x2(in, sat, __NV_E5M2);
      std::printf("f32x2 %s %08x %08x %04x\n", sname, p.x, p.y, unsigned(out));
    }
    for (const auto p : kF64Pairs) {
      const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
      const __nv_fp8x2_storage_t out = __nv_cvt_double2_to_fp8x2(in, sat, __NV_E5M2);
      std::printf("f64x2 %s %016llx %016llx %04x\n", sname,
                  static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
    }
    for (const auto p : kF16Pairs) {
      const __half2_raw in{p.x, p.y};
      const __nv_fp8x2_storage_t out = __nv_cvt_halfraw2_to_fp8x2(in, sat, __NV_E5M2);
      std::printf("f16x2 %s %04x %04x %04x\n", sname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
    for (const auto p : kBf16Pairs) {
      const __nv_bfloat162_raw in{p.x, p.y};
      const __nv_fp8x2_storage_t out = __nv_cvt_bfloat16raw2_to_fp8x2(in, sat, __NV_E5M2);
      std::printf("bf16x2 %s %04x %04x %04x\n", sname, unsigned(p.x), unsigned(p.y), unsigned(out));
    }
  }

  // All 256 codes in lane x paired asymmetrically with lane y, plus explicit special pairs.
  for (unsigned lo = 0; lo < 256u; ++lo) {
    const unsigned hi = (lo * 37u + 91u) & 0xFFu;
    const __nv_fp8x2_storage_t raw = static_cast<__nv_fp8x2_storage_t>(lo | (hi << 8));
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E5M2);
    const __nv_bfloat162_raw b = __nv_cvt_fp8x2_to_bf162raw(raw, __NV_E5M2);
    std::printf("widenx2 %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  for (uint16_t raw : kSpecialPacked) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E5M2);
    const __nv_bfloat162_raw b = __nv_cvt_fp8x2_to_bf162raw(raw, __NV_E5M2);
    std::printf("widenx2_sp %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
