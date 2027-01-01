// SPDX-License-Identifier: Apache-2.0
// Isolated relocated consumer check for const __nv_bfloat162 overloads and small-float packed
// conversions at signed-zero boundaries.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

uint32_t f32_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

template <class SmallPacked>
void emit_small(const char* tag, const __nv_bfloat162& c) {
  const SmallPacked packed(c);
  const __nv_bfloat162 widened = static_cast<__nv_bfloat162>(packed);
  const __nv_bfloat162_raw wraw = static_cast<__nv_bfloat162_raw>(widened);
  std::printf("%s %04x %04x %04x\n", tag, unsigned(packed.__x), unsigned(wraw.x), unsigned(wraw.y));
}

void inspect_const(const char* label, const __nv_bfloat162& c) {
  const __nv_bfloat162_raw raw = static_cast<__nv_bfloat162_raw>(c);
  const __nv_bfloat162 copy(c);
  const __nv_bfloat162_raw craw = static_cast<__nv_bfloat162_raw>(copy);
  const float fx = static_cast<float>(c.x);
  const float fy = static_cast<float>(c.y);
  const int bx = static_cast<bool>(c.x) ? 1 : 0;
  const int by = static_cast<bool>(c.y) ? 1 : 0;
  const float2 f2 = __bfloat1622float2(c);
  const uint16_t lo = __bfloat16_as_ushort(__low2bfloat16(c));
  const uint16_t hi = __bfloat16_as_ushort(__high2bfloat16(c));
  std::printf("const %s %04x %04x %04x %04x %04x %04x %d %d %08x %08x %08x %08x\n",
              label,
              unsigned(raw.x), unsigned(raw.y),
              unsigned(craw.x), unsigned(craw.y),
              unsigned(lo), unsigned(hi),
              bx, by,
              f32_bits(fx), f32_bits(fy),
              f32_bits(f2.x), f32_bits(f2.y));

  emit_small<__nv_fp8x2_e4m3>("e4m3x2", c);
  emit_small<__nv_fp8x2_ue5m3>("ue5m3x2", c);
  emit_small<__nv_fp6x2_e2m3>("e2m3x2", c);

  const __nv_fp8x2_storage_t e5 = __nv_cvt_bfloat16raw2_to_fp8x2(raw, __NV_SATFINITE, __NV_E5M2);
  const __nv_bfloat162_raw e5w = __nv_cvt_fp8x2_to_bf162raw(e5, __NV_E5M2);
  std::printf("e5m2x2_raw %04x %04x %04x\n", unsigned(e5), unsigned(e5w.x), unsigned(e5w.y));

  const __nv_fp6x2_storage_t f6 = __nv_cvt_bfloat16raw2_to_fp6x2(raw, __NV_E3M2, cudaRoundNearest);
  const __nv_bfloat162_raw f6w = __nv_cvt_fp6x2_to_bf162raw(f6, __NV_E3M2);
  std::printf("e3m2x2_raw %04x %04x %04x\n", unsigned(f6), unsigned(f6w.x), unsigned(f6w.y));

  const __nv_fp4x2_storage_t f4 = __nv_cvt_bfloat16raw2_to_fp4x2(raw, __NV_E2M1, cudaRoundNearest);
  const __nv_bfloat162_raw f4w = __nv_cvt_fp4x2_to_bf162raw(f4, __NV_E2M1);
  std::printf("e2m1x2_raw %04x %04x %04x\n", unsigned(f4), unsigned(f4w.x), unsigned(f4w.y));
}

struct Case {
  const char* name;
  uint16_t x;
  uint16_t y;
};

constexpr Case kCases[] = {
    {"pz_nz", 0x0000u, 0x8000u},        // (+0.0, -0.0)
    {"nz_pz", 0x8000u, 0x0000u},        // (-0.0, +0.0)
    {"nz_nz", 0x8000u, 0x8000u},        // (-0.0, -0.0)
    {"pz_psub", 0x0000u, 0x0001u},      // (+0.0, +min_subnormal)
    {"nsub_nz", 0x8001u, 0x8000u},      // (-min_subnormal, -0.0)
    {"nz_one", 0x8000u, 0x3F80u},       // (-0.0, +1.0)
    {"mone_pz", 0xBF80u, 0x0000u},      // (-1.0, +0.0)
    {"nz_tiny", 0x8000u, 0x3C00u},      // (-0.0, +2^-7)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const __nv_bfloat162_raw r{tc.x, tc.y};
    const __nv_bfloat162 from_raw(r);
    inspect_const(tc.name, from_raw);

    const __nv_bfloat16 lx(__nv_bfloat16_raw{tc.x});
    const __nv_bfloat16 hy(__nv_bfloat16_raw{tc.y});
    const __nv_bfloat162 from_lanes(lx, hy);
    const __nv_bfloat162_raw lraw = static_cast<__nv_bfloat162_raw>(from_lanes);
    std::printf("lanes %s %04x %04x\n", tc.name, unsigned(lraw.x), unsigned(lraw.y));
  }
  return 0;
}
