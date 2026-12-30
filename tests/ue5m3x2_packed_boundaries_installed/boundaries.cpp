// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp8.h (ue5m3x2) lane-order, rounding, saturation, and special-value boundaries.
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

// Asymmetric (x != y) pairs covering lane order, subnormal lower boundaries,
// normal midpoints, FP16-overflowing codes (248..254), MAXNORM/overflow saturation,
// infinities, and signed qNaN/sNaN payloads.
constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x36800000u},  // (+0.0, 2^-18 midpoint)
    {0x80000000u, 0x37000000u},  // (-0.0, 2^-17 min sub)
    {0x367FFFFFu, 0x36800001u},  // (2^-18 - ulp, 2^-18 + ulp)
    {0x38800000u, 0xBF800000u},  // (2^-14, -1.0)
    {0x3F880000u, 0x47800000u},  // (1.0625, 65536.0)
    {0x47E00000u, 0x47E00001u},  // (114688.0, 114688.0 + ulp)
    {0x47EFFFFFu, 0x47F00000u},  // (122880.0 - ulp, 122880.0)
    {0xC7E00000u, 0x48000000u},  // (-114688.0, 131072.0)
    {0x47E00000u, 0xFF7FFFFFu},  // (114688.0, -FLT_MAX)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFF800000u, 0x3F800000u},  // (-Inf, 1.0)
    {0x7FC00000u, 0x47E00000u},  // (+qNaN, 114688.0)
    {0xFFC00000u, 0x00000000u},  // (-qNaN, +0.0)
    {0x7FC12345u, 0xFF800000u},  // (+qNaN payload, -Inf)
    {0xFF800001u, 0x47800000u},  // (-sNaN, 65536.0)
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x3ED0000000000000ull},  // (+0.0, 2^-18)
    {0x8000000000000000ull, 0x3EE0000000000000ull},  // (-0.0, 2^-17)
    {0x3FF0000000000000ull, 0xBFF1000000000000ull},  // (1.0, -1.0625)
    {0x40F0000000000000ull, 0x40FC000000000000ull},  // (65536.0, 114688.0)
    {0x40FC000000000000ull, 0x40FC000000000001ull},  // (114688.0, 114688.0 + ulp)
    {0x40FE000000000000ull, 0x4100000000000000ull},  // (122880.0, 131072.0)
    {0x40FC000000000000ull, 0xFFEFFFFFFFFFFFFFull},  // (114688.0, -DBL_MAX)
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},  // (+Inf, -Inf)
    {0xFFF0000000000000ull, 0x3FF0000000000000ull},  // (-Inf, 1.0)
    {0x7FF8000000000000ull, 0x40FC000000000000ull},  // (+qNaN, 114688.0)
    {0xFFF8000000000000ull, 0x0000000000000000ull},  // (-qNaN, +0.0)
    {0x7FF8000000000001ull, 0xFFF0000000000000ull},  // (+qNaN payload, -Inf)
    {0xFFF0000000000001ull, 0x40F0000000000000ull},  // (-sNaN, 65536.0)
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x0040u},  // (+0.0, 2^-18)
    {0x8000u, 0x0080u},  // (-0.0, 2^-17)
    {0x0001u, 0x0400u},  // (+min_sub, 2^-14)
    {0x3C00u, 0xBC40u},  // (1.0, -1.0625)
    {0x7BFFu, 0xFBFFu},  // (+HALF_MAX, -HALF_MAX)
    {0x7C00u, 0xFC00u},  // (+Inf, -Inf)
    {0xFC00u, 0x3C00u},  // (-Inf, 1.0)
    {0x7E00u, 0x7BFFu},  // (+qNaN, HALF_MAX)
    {0xFE00u, 0x0000u},  // (-qNaN, +0.0)
    {0x7E55u, 0xFC00u},  // (+qNaN payload, -Inf)
    {0xFC01u, 0x3C00u},  // (-sNaN, 1.0)
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x3680u},  // (+0.0, 2^-18)
    {0x8000u, 0x3700u},  // (-0.0, 2^-17)
    {0x3F80u, 0xBF88u},  // (1.0, -1.0625)
    {0x4780u, 0x47E0u},  // (65536.0, 114688.0)
    {0x47E0u, 0x47E1u},  // (114688.0, 114688.0 + ulp)
    {0x47F0u, 0x4800u},  // (122880.0, 131072.0)
    {0x47E0u, 0xFF7Fu},  // (114688.0, -BF16_MAX)
    {0x7F80u, 0xFF80u},  // (+Inf, -Inf)
    {0xFF80u, 0x3F80u},  // (-Inf, 1.0)
    {0x7FC0u, 0x47E0u},  // (+qNaN, 114688.0)
    {0xFFC0u, 0x0000u},  // (-qNaN, +0.0)
    {0x7FC5u, 0xFF80u},  // (+qNaN payload, -Inf)
    {0xFF81u, 0x4780u},  // (-sNaN, 65536.0)
};

constexpr uint16_t kSpecialPacked[] = {
    0xFF00u,  // lo=0x00 (0.0), hi=0xFF (NaN)
    0x00FFu,  // lo=0xFF (NaN), hi=0x00 (0.0)
    0xF8F7u,  // lo=0xF7 (finite half), hi=0xF8 (overflows half to +Inf)
    0xF7F8u,  // lo=0xF8 (+Inf in half), hi=0xF7 (finite half)
    0xFFFEu,  // lo=0xFE (114688.0), hi=0xFF (NaN)
    0xFEFFu,  // lo=0xFF (NaN), hi=0xFE (114688.0)
    0xFEF8u,  // lo=0xF8 (65536.0), hi=0xFE (114688.0)
    0xF8FEu,  // lo=0xFE (114688.0), hi=0xF8 (65536.0)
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
        const __nv_fp8x2_storage_t out = __nv_cvt_float2_to_ue5m3x2(in, sat, mode);
        std::printf("f32x2 %s %s %08x %08x %04x\n", sname, mname, p.x, p.y, unsigned(out));
      }
      for (const auto p : kF64Pairs) {
        const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
        const __nv_fp8x2_storage_t out = __nv_cvt_double2_to_ue5m3x2(in, sat, mode);
        std::printf("f64x2 %s %s %016llx %016llx %04x\n", sname, mname,
                    static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
      }
      for (const auto p : kF16Pairs) {
        const __half2_raw in{p.x, p.y};
        const __nv_fp8x2_storage_t out = __nv_cvt_half2raw_to_ue5m3x2(in, sat, mode);
        std::printf("f16x2 %s %s %04x %04x %04x\n", sname, mname, unsigned(p.x), unsigned(p.y), unsigned(out));
      }
      for (const auto p : kBf16Pairs) {
        const __nv_bfloat162_raw in{p.x, p.y};
        const __nv_fp8x2_storage_t out = __nv_cvt_bfloat162raw_to_ue5m3x2(in, sat, mode);
        std::printf("bf16x2 %s %s %04x %04x %04x\n", sname, mname, unsigned(p.x), unsigned(p.y), unsigned(out));
      }
    }
  }

  // All 256 codes in lane x paired asymmetrically with lane y, plus explicit special pairs.
  for (unsigned lo = 0; lo < 256u; ++lo) {
    const unsigned hi = (lo * 37u + 91u) & 0xFFu;
    const __nv_fp8x2_storage_t raw = static_cast<__nv_fp8x2_storage_t>(lo | (hi << 8));
    const __half2_raw h = __nv_cvt_ue5m3x2_to_halfraw2(raw);
    const __nv_bfloat162_raw b = __nv_cvt_ue5m3x2_to_bf162raw(raw);
    std::printf("widenx2 %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  for (uint16_t raw : kSpecialPacked) {
    const __half2_raw h = __nv_cvt_ue5m3x2_to_halfraw2(raw);
    const __nv_bfloat162_raw b = __nv_cvt_ue5m3x2_to_bf162raw(raw);
    std::printf("widenx2_sp %04x %04x %04x %04x %04x\n", unsigned(raw),
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
