// SPDX-License-Identifier: Apache-2.0
// Verify exact raw words for free scalar FP8 NaN canonicalization and
// signed-zero preservation across float, double, __half_raw, and __nv_bfloat16_raw.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

static float f32_from_bits(uint32_t u) {
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

static double f64_from_bits(uint64_t u) {
  double v = 0.0;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

int main() {
  const __nv_saturation_t sats[] = {__NV_NOSAT, __NV_SATFINITE};
  const __nv_fp8_interpretation_t kinds[] = {__NV_E4M3, __NV_E5M2};

  // Signed zeros, subnormal underflow to +/-0, +/-inf, +qNaN, +sNaN, -qNaN, -sNaN, payload NaNs.
  const uint32_t f32_cases[] = {
      0x00000000u, 0x80000000u,  // +0.0, -0.0
      0x00000001u, 0x80000001u,  // min subnormal -> +0.0, -0.0
      0x7f800000u, 0xff800000u,  // +inf, -inf
      0x7fc00000u, 0xffc00000u,  // +qNaN, -qNaN
      0x7f800001u, 0xff800001u,  // +sNaN, -sNaN
      0x7fffffffu, 0xffffffffu,  // max-payload +NaN, -NaN
  };
  for (uint32_t u : f32_cases) {
    const float x = f32_from_bits(u);
    for (auto sat : sats) {
      for (auto kind : kinds) {
        const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(x, sat, kind);
        std::printf("f32 %08x %d %d -> %02x\n", u, int(sat), int(kind), unsigned(c));
      }
    }
  }

  const uint64_t f64_cases[] = {
      0x0000000000000000ULL, 0x8000000000000000ULL,  // +0.0, -0.0
      0x0000000000000001ULL, 0x8000000000000001ULL,  // min subnormal -> +0.0, -0.0
      0x7ff0000000000000ULL, 0xfff0000000000000ULL,  // +inf, -inf
      0x7ff8000000000000ULL, 0xfff8000000000000ULL,  // +qNaN, -qNaN
      0x7ff0000000000001ULL, 0xfff0000000000001ULL,  // +sNaN, -sNaN
      0x7ff4000000000000ULL, 0xfff4000000000000ULL,  // payload bit 50 set (+, -)
      0x7fffffffffffffffULL, 0xffffffffffffffffULL,  // all payload bits set (+, -)
  };
  for (uint64_t u : f64_cases) {
    const double x = f64_from_bits(u);
    for (auto sat : sats) {
      for (auto kind : kinds) {
        const __nv_fp8_storage_t c = __nv_cvt_double_to_fp8(x, sat, kind);
        std::printf("f64 %016llx %d %d -> %02x\n", static_cast<unsigned long long>(u),
                    int(sat), int(kind), unsigned(c));
      }
    }
  }

  const uint16_t f16_cases[] = {
      0x0000u, 0x8000u,  // +0.0, -0.0
      0x0001u, 0x8001u,  // min subnormal
      0x7c00u, 0xfc00u,  // +inf, -inf
      0x7e00u, 0xfe00u,  // +qNaN, -qNaN
      0x7c01u, 0xfc01u,  // +sNaN, -sNaN
      0x7fffu, 0xffffu,  // max-payload NaNs
  };
  for (uint16_t u : f16_cases) {
    const __half_raw h{u};
    for (auto sat : sats) {
      for (auto kind : kinds) {
        const __nv_fp8_storage_t c = __nv_cvt_halfraw_to_fp8(h, sat, kind);
        std::printf("f16 %04x %d %d -> %02x\n", unsigned(u), int(sat), int(kind), unsigned(c));
      }
    }
  }

  const uint16_t bf16_cases[] = {
      0x0000u, 0x8000u,  // +0.0, -0.0
      0x0001u, 0x8001u,  // min subnormal
      0x7f80u, 0xff80u,  // +inf, -inf
      0x7fc0u, 0xffc0u,  // +qNaN, -qNaN
      0x7f81u, 0xff81u,  // +sNaN, -sNaN
      0x7fffu, 0xffffu,  // max-payload NaNs
  };
  for (uint16_t u : bf16_cases) {
    const __nv_bfloat16_raw b{u};
    for (auto sat : sats) {
      for (auto kind : kinds) {
        const __nv_fp8_storage_t c = __nv_cvt_bfloat16raw_to_fp8(b, sat, kind);
        std::printf("bf16 %04x %d %d -> %02x\n", unsigned(u), int(sat), int(kind), unsigned(c));
      }
    }
  }

  // Widening: all 256 FP8 codes to __half_raw and __nv_bfloat16_raw for E4M3 and E5M2,
  // covering +0.0 (0x00), -0.0 (0x80), E5M2 +/-inf (0x7C/0xFC), and all NaN codes.
  for (unsigned code = 0; code < 256; ++code) {
    for (auto kind : kinds) {
      const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), kind);
      const __nv_bfloat16_raw b = __nv_cvt_fp8_to_bf16raw(static_cast<__nv_fp8_storage_t>(code), kind);
      std::printf("widen %02x %d -> %04x %04x\n", code, int(kind), unsigned(h.x), unsigned(b.x));
    }
  }
  return 0;
}
