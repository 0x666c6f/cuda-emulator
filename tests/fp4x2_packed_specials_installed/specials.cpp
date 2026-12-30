// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for packed cuda_fp4.h (fp4x2) lane-order, signed-zero, and special-value conversions.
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

// Asymmetric (x != y) pairs exercising nibble lane order, signed zeros, subnormal underflow,
// tie boundaries, saturation, infinities, and signed qNaN/sNaN payloads.
constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x80000000u},  // (+0.0, -0.0)
    {0x80000000u, 0x00000000u},  // (-0.0, +0.0)
    {0x00000001u, 0x80000001u},  // (+min_sub, -min_sub)
    {0x80000001u, 0x3E800000u},  // (-min_sub, +0.25)
    {0x3F000000u, 0xBF400000u},  // (+0.5, -0.75)
    {0x40C00000u, 0xC0D00000u},  // (+6.0, -6.5)
    {0x7F7FFFFFu, 0xFF7FFFFFu},  // (+FLT_MAX, -FLT_MAX)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFF800000u, 0x00000000u},  // (-Inf, +0.0)
    {0x80000000u, 0x7F800000u},  // (-0.0, +Inf)
    {0x7FC00000u, 0xFF800000u},  // (+qNaN, -Inf)
    {0xFFC00000u, 0x80000000u},  // (-qNaN, -0.0)
    {0x7FC12345u, 0xC0C00000u},  // (+qNaN payload, -6.0)
    {0xFF800001u, 0x40C00000u},  // (-sNaN, +6.0)
    {0x7F800001u, 0xFFC12345u},  // (+sNaN, -qNaN payload)
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x8000000000000000ull},  // (+0.0, -0.0)
    {0x8000000000000000ull, 0x0000000000000000ull},  // (-0.0, +0.0)
    {0x0000000000000001ull, 0x8000000000000001ull},  // (+min_sub, -min_sub)
    {0x8000000000000001ull, 0x3FD0000000000000ull},  // (-min_sub, +0.25)
    {0x3FE0000000000000ull, 0xBFE8000000000000ull},  // (+0.5, -0.75)
    {0x4018000000000000ull, 0xC01A000000000000ull},  // (+6.0, -6.5)
    {0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull},  // (+DBL_MAX, -DBL_MAX)
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},  // (+Inf, -Inf)
    {0xFFF0000000000000ull, 0x0000000000000000ull},  // (-Inf, +0.0)
    {0x7FF8000000000000ull, 0xFFF0000000000000ull},  // (+qNaN, -Inf)
    {0xFFF8000000000000ull, 0x8000000000000000ull},  // (-qNaN, -0.0)
    {0x7FF8000000000001ull, 0xC018000000000000ull},  // (+qNaN payload, -6.0)
    {0xFFF0000000000001ull, 0x4018000000000000ull},  // (-sNaN, +6.0)
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x0001u, 0x8001u},  // (+min_sub, -min_sub)
    {0x8001u, 0x3400u},  // (-min_sub, +0.25)
    {0x3800u, 0xBA00u},  // (+0.5, -0.75)
    {0x4600u, 0xC680u},  // (+6.0, -6.5)
    {0x7BFFu, 0xFBFFu},  // (+HALF_MAX, -HALF_MAX)
    {0x7C00u, 0xFC00u},  // (+Inf, -Inf)
    {0xFC00u, 0x0000u},  // (-Inf, +0.0)
    {0x7E00u, 0xFC00u},  // (+qNaN, -Inf)
    {0xFE00u, 0x8000u},  // (-qNaN, -0.0)
    {0x7E55u, 0xC600u},  // (+qNaN payload, -6.0)
    {0xFC01u, 0x4600u},  // (-sNaN, +6.0)
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x8000u},  // (+0.0, -0.0)
    {0x8000u, 0x0000u},  // (-0.0, +0.0)
    {0x0001u, 0x8001u},  // (+min_sub, -min_sub)
    {0x8001u, 0x3E80u},  // (-min_sub, +0.25)
    {0x3F00u, 0xBF40u},  // (+0.5, -0.75)
    {0x40C0u, 0xC0D0u},  // (+6.0, -6.5)
    {0x7F7Fu, 0xFF7Fu},  // (+BF16_MAX, -BF16_MAX)
    {0x7F80u, 0xFF80u},  // (+Inf, -Inf)
    {0xFF80u, 0x0000u},  // (-Inf, +0.0)
    {0x7FC0u, 0xFF80u},  // (+qNaN, -Inf)
    {0xFFC0u, 0x8000u},  // (-qNaN, -0.0)
    {0x7FC5u, 0xC0C0u},  // (+qNaN payload, -6.0)
    {0xFF81u, 0x40C0u},  // (-sNaN, +6.0)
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

  // Exhaustive widening over all 256 possible packed FP4x2 byte values.
  for (unsigned raw = 0; raw < 256u; ++raw) {
    const __nv_fp4x2_storage_t byte = static_cast<__nv_fp4x2_storage_t>(raw);
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    const __nv_bfloat162_raw b = __nv_cvt_fp4x2_to_bf162raw(byte, __NV_E2M1);
    std::printf("widenx2 %02x %04x %04x %04x %04x\n", raw,
                unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
  }
  return 0;
}
