// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp6.h (fp6x2) lane-order, signed-zero, and special-value conversions.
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

constexpr __nv_fp6_interpretation_t kKinds[2] = {__NV_E2M3, __NV_E3M2};
constexpr const char* kKindNames[2] = {"e2m3", "e3m2"};
constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

// Asymmetric (x != y) pairs exercising lane order, signed zeros, subnormal underflow,
// saturation, infinities, and signed qNaN/sNaN payloads.
constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x80000000u},  // (+0.0, -0.0)
    {0x80000000u, 0x00000000u},  // (-0.0, +0.0)
    {0x00000001u, 0x80000001u},  // (+min_sub, -min_sub)
    {0x80000001u, 0x3D800000u},  // (-min_sub, +0.0625)
    {0x3E000000u, 0xBE800000u},  // (+0.125, -0.25)
    {0x40F00000u, 0xC0F80000u},  // (+7.5, -7.75)
    {0xC1E00000u, 0x41F00000u},  // (-28.0, +30.0)
    {0x7F7FFFFFu, 0xFF7FFFFFu},  // (+FLT_MAX, -FLT_MAX)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFF800000u, 0x00000000u},  // (-Inf, +0.0)
    {0x80000000u, 0x7F800000u},  // (-0.0, +Inf)
    {0x7FC00000u, 0xFF800000u},  // (+qNaN, -Inf)
    {0xFFC00000u, 0x80000000u},  // (-qNaN, -0.0)
    {0x7FC12345u, 0xC0F00000u},  // (+qNaN payload, -7.5)
    {0xFF800001u, 0x41E00000u},  // (-sNaN, +28.0)
    {0x7F800001u, 0xFFC12345u},  // (+sNaN, -qNaN payload)
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x8000000000000000ull},  // (+0.0, -0.0)
    {0x8000000000000000ull, 0x0000000000000000ull},  // (-0.0, +0.0)
    {0x0000000000000001ull, 0x8000000000000001ull},  // (+min_sub, -min_sub)
    {0x3FB0000000000000ull, 0xBFC0000000000000ull},  // (+0.0625, -0.125)
    {0x3FD0000000000000ull, 0xBFD0000000000000ull},  // (+0.25, -0.25)
    {0x401E000000000000ull, 0xC01F000000000000ull},  // (+7.5, -7.75)
    {0xC03C000000000000ull, 0x403E000000000000ull},  // (-28.0, +30.0)
    {0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull},  // (+DBL_MAX, -DBL_MAX)
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},  // (+Inf, -Inf)
    {0xFFF0000000000000ull, 0x0000000000000000ull},  // (-Inf, +0.0)
    {0x7FF8000000000000ull, 0xFFF0000000000000ull},  // (+qNaN, -Inf)
    {0xFFF8000000000000ull, 0x8000000000000000ull},  // (-qNaN, -0.0)
    {0x7FF8000000000001ull, 0xC01E000000000000ull},  // (+qNaN payload, -7.5)
    {0xFFF0000000000001ull, 0x403C000000000000ull},  // (-sNaN, +28.0)
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x0001u, 0x8001u},  // (+min_sub, -min_sub)
    {0x2C00u, 0xB000u},  // (+0.0625, -0.125)
    {0x3400u, 0xB400u},  // (+0.25, -0.25)
    {0x4780u, 0xC7C0u},  // (+7.5, -7.75)
    {0xCF00u, 0x4F80u},  // (-28.0, +30.0)
    {0x7BFFu, 0xFBFFu},  // (+HALF_MAX, -HALF_MAX)
    {0x7C00u, 0xFC00u},  // (+Inf, -Inf)
    {0xFC00u, 0x0000u},  // (-Inf, +0.0)
    {0x7E00u, 0xFC00u},  // (+qNaN, -Inf)
    {0xFE00u, 0x8000u},  // (-qNaN, -0.0)
    {0x7E55u, 0xC780u},  // (+qNaN payload, -7.5)
    {0xFC01u, 0x4F00u},  // (-sNaN, +28.0)
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x0001u, 0x8001u},  // (+min_sub, -min_sub)
    {0x3D80u, 0xBE00u},  // (+0.0625, -0.125)
    {0x3E80u, 0xBE80u},  // (+0.25, -0.25)
    {0x40F0u, 0xC0F8u},  // (+7.5, -7.75)
    {0xC1E0u, 0x41F0u},  // (-28.0, +30.0)
    {0x7F7Fu, 0xFF7Fu},  // (+BF16_MAX, -BF16_MAX)
    {0x7F80u, 0xFF80u},  // (+Inf, -Inf)
    {0xFF80u, 0x0000u},  // (-Inf, +0.0)
    {0x7FC0u, 0xFF80u},  // (+qNaN, -Inf)
    {0xFFC0u, 0x8000u},  // (-qNaN, -0.0)
    {0x7FC5u, 0xC0F0u},  // (+qNaN payload, -7.5)
    {0xFF81u, 0x41E0u},  // (-sNaN, +28.0)
};

constexpr uint16_t kSpecialPacked[] = {
    0x2000u,  // lo=+0.0, hi=-0.0
    0x0020u,  // lo=-0.0, hi=+0.0
    0x3F1Fu,  // lo=+MAXNORM, hi=-MAXNORM
    0x1F3Fu,  // lo=-MAXNORM, hi=+MAXNORM
    0x2101u,  // lo=+min_sub, hi=-min_sub
    0x0121u,  // lo=-min_sub, hi=+min_sub
    0x1F00u,  // lo=+0.0, hi=+MAXNORM
    0x3F20u,  // lo=-0.0, hi=-MAXNORM
};

}  // namespace

int main() {
  for (int ki = 0; ki < 2; ++ki) {
    const auto kind = kKinds[ki];
    const char* kname = kKindNames[ki];
    for (int mi = 0; mi < 4; ++mi) {
      const auto mode = kModes[mi];
      const char* mname = kModeNames[mi];

      for (const auto p : kF32Pairs) {
        const float2 in{f32_from_bits(p.x), f32_from_bits(p.y)};
        const __nv_fp6x2_storage_t out = __nv_cvt_float2_to_fp6x2(in, kind, mode);
        std::printf("f32x2 %s %s %08x %08x %04x\n", kname, mname, p.x, p.y, unsigned(out));
      }
      for (const auto p : kF64Pairs) {
        const double2 in{f64_from_bits(p.x), f64_from_bits(p.y)};
        const __nv_fp6x2_storage_t out = __nv_cvt_double2_to_fp6x2(in, kind, mode);
        std::printf("f64x2 %s %s %016llx %016llx %04x\n", kname, mname,
                    static_cast<unsigned long long>(p.x), static_cast<unsigned long long>(p.y), unsigned(out));
      }
      for (const auto p : kF16Pairs) {
        const __half2_raw in{p.x, p.y};
        const __nv_fp6x2_storage_t out = __nv_cvt_halfraw2_to_fp6x2(in, kind, mode);
        std::printf("f16x2 %s %s %04x %04x %04x\n", kname, mname, unsigned(p.x), unsigned(p.y), unsigned(out));
      }
      for (const auto p : kBf16Pairs) {
        const __nv_bfloat162_raw in{p.x, p.y};
        const __nv_fp6x2_storage_t out = __nv_cvt_bfloat16raw2_to_fp6x2(in, kind, mode);
        std::printf("bf16x2 %s %s %04x %04x %04x\n", kname, mname, unsigned(p.x), unsigned(p.y), unsigned(out));
      }
    }

    // All 64 valid 6-bit codes in lane x paired asymmetrically with lane y, plus explicit special pairs.
    for (unsigned lo = 0; lo < 64u; ++lo) {
      const unsigned hi = (lo * 17u + 33u) & 0x3Fu;
      const __nv_fp6x2_storage_t raw = static_cast<__nv_fp6x2_storage_t>(lo | (hi << 8));
      const __half2_raw h = __nv_cvt_fp6x2_to_halfraw2(raw, kind);
      const __nv_bfloat162_raw b = __nv_cvt_fp6x2_to_bf162raw(raw, kind);
      std::printf("widenx2 %s %04x %04x %04x %04x %04x\n", kname, unsigned(raw),
                  unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
    }
    for (uint16_t raw : kSpecialPacked) {
      const __half2_raw h = __nv_cvt_fp6x2_to_halfraw2(raw, kind);
      const __nv_bfloat162_raw b = __nv_cvt_fp6x2_to_bf162raw(raw, kind);
      std::printf("widenx2_sp %s %04x %04x %04x %04x %04x\n", kname, unsigned(raw),
                  unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
    }
  }
  return 0;
}
