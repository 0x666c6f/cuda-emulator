// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp4.h signed-zero, halfway-neighbor, and special-value conversions.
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

constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

// Exact E2M1 halfway midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
// Each midpoint is tested at (mid - 1 ULP), mid, and (mid + 1 ULP) for both signs.
constexpr uint32_t kF32Midpoints[] = {
    0x3E800000u,  // 0.25
    0x3F400000u,  // 0.75
    0x3FA00000u,  // 1.25
    0x3FE00000u,  // 1.75
    0x40200000u,  // 2.5
    0x40600000u,  // 3.5
    0x40A00000u,  // 5.0
};

constexpr uint64_t kF64Midpoints[] = {
    0x3FD0000000000000ull,  // 0.25
    0x3FE8000000000000ull,  // 0.75
    0x3FF4000000000000ull,  // 1.25
    0x3FFC000000000000ull,  // 1.75
    0x4004000000000000ull,  // 2.5
    0x400C000000000000ull,  // 3.5
    0x4014000000000000ull,  // 5.0
};

constexpr uint16_t kF16Midpoints[] = {
    0x3400u,  // 0.25
    0x3A00u,  // 0.75
    0x3D00u,  // 1.25
    0x3F00u,  // 1.75
    0x4100u,  // 2.5
    0x4300u,  // 3.5
    0x4500u,  // 5.0
};

constexpr uint16_t kBf16Midpoints[] = {
    0x3E80u,  // 0.25
    0x3F40u,  // 0.75
    0x3FA0u,  // 1.25
    0x3FE0u,  // 1.75
    0x4020u,  // 2.5
    0x4060u,  // 3.5
    0x40A0u,  // 5.0
};

constexpr uint32_t kF32Specials[] = {
    0x00000000u, 0x80000000u,  // +0.0, -0.0
    0x00000001u, 0x80000001u,  // +min_sub, -min_sub
    0x40C00000u, 0xC0C00000u,  // +6.0, -6.0 (MAXNORM)
    0x40C00001u, 0xC0C00001u,  // +6.0+ulp, -6.0-ulp
    0x7F7FFFFFu, 0xFF7FFFFFu,  // +FLT_MAX, -FLT_MAX
    0x7F800000u, 0xFF800000u,  // +Inf, -Inf
    0x7FC00000u, 0xFFC00000u,  // +qNaN, -qNaN
    0x7FC12345u, 0xFFC12345u,  // +qNaN payload, -qNaN payload
    0x7F800001u, 0xFF800001u,  // +sNaN, -sNaN
};

constexpr uint64_t kF64Specials[] = {
    0x0000000000000000ull, 0x8000000000000000ull,  // +0.0, -0.0
    0x0000000000000001ull, 0x8000000000000001ull,  // +min_sub, -min_sub
    0x4018000000000000ull, 0xC018000000000000ull,  // +6.0, -6.0
    0x4018000000000001ull, 0xC018000000000001ull,  // +6.0+ulp, -6.0-ulp
    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,  // +DBL_MAX, -DBL_MAX
    0x7FF0000000000000ull, 0xFFF0000000000000ull,  // +Inf, -Inf
    0x7FF8000000000000ull, 0xFFF8000000000000ull,  // +qNaN, -qNaN
    0x7FF8000000000001ull, 0xFFF8000000000001ull,  // +qNaN payload, -qNaN payload
    0x7FF0000000000001ull, 0xFFF0000000000001ull,  // +sNaN, -sNaN
};

constexpr uint16_t kF16Specials[] = {
    0x0000u, 0x8000u,  // +0.0, -0.0
    0x0001u, 0x8001u,  // +min_sub, -min_sub
    0x4600u, 0xC600u,  // +6.0, -6.0
    0x4601u, 0xC601u,  // +6.0+ulp, -6.0-ulp
    0x7BFFu, 0xFBFFu,  // +HALF_MAX, -HALF_MAX
    0x7C00u, 0xFC00u,  // +Inf, -Inf
    0x7E00u, 0xFE00u,  // +qNaN, -qNaN
    0x7E55u, 0xFE55u,  // +qNaN payload, -qNaN payload
    0x7C01u, 0xFC01u,  // +sNaN, -sNaN
};

constexpr uint16_t kBf16Specials[] = {
    0x0000u, 0x8000u,  // +0.0, -0.0
    0x0001u, 0x8001u,  // +min_sub, -min_sub
    0x40C0u, 0xC0C0u,  // +6.0, -6.0
    0x40C1u, 0xC0C1u,  // +6.0+ulp, -6.0-ulp
    0x7F7Fu, 0xFF7Fu,  // +BF16_MAX, -BF16_MAX
    0x7F80u, 0xFF80u,  // +Inf, -Inf
    0x7FC0u, 0xFFC0u,  // +qNaN, -qNaN
    0x7FC5u, 0xFFC5u,  // +qNaN payload, -qNaN payload
    0x7F81u, 0xFF81u,  // +sNaN, -sNaN
};

}  // namespace

int main() {
  for (int mi = 0; mi < 4; ++mi) {
    const auto mode = kModes[mi];
    const char* mname = kModeNames[mi];

    for (uint32_t bits : kF32Specials) {
      const __nv_fp4_storage_t out = __nv_cvt_float_to_fp4(f32_from_bits(bits), __NV_E2M1, mode);
      std::printf("f32_sp %s %08x %02x\n", mname, bits, unsigned(out));
    }
    for (uint32_t mid : kF32Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint32_t sign : {0u, 0x80000000u}) {
          const uint32_t bits = sign | (mid + static_cast<uint32_t>(delta));
          const __nv_fp4_storage_t out = __nv_cvt_float_to_fp4(f32_from_bits(bits), __NV_E2M1, mode);
          std::printf("f32_mid %s %08x %02x\n", mname, bits, unsigned(out));
        }
      }
    }

    for (uint64_t bits : kF64Specials) {
      const __nv_fp4_storage_t out = __nv_cvt_double_to_fp4(f64_from_bits(bits), __NV_E2M1, mode);
      std::printf("f64_sp %s %016llx %02x\n", mname, static_cast<unsigned long long>(bits), unsigned(out));
    }
    for (uint64_t mid : kF64Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint64_t sign : {0ull, 0x8000000000000000ull}) {
          const uint64_t bits = sign | (mid + static_cast<uint64_t>(static_cast<int64_t>(delta)));
          const __nv_fp4_storage_t out = __nv_cvt_double_to_fp4(f64_from_bits(bits), __NV_E2M1, mode);
          std::printf("f64_mid %s %016llx %02x\n", mname, static_cast<unsigned long long>(bits), unsigned(out));
        }
      }
    }

    for (uint16_t bits : kF16Specials) {
      const __nv_fp4_storage_t out = __nv_cvt_halfraw_to_fp4(__half_raw{bits}, __NV_E2M1, mode);
      std::printf("f16_sp %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
    }
    for (uint16_t mid : kF16Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(mid + delta));
          const __nv_fp4_storage_t out = __nv_cvt_halfraw_to_fp4(__half_raw{bits}, __NV_E2M1, mode);
          std::printf("f16_mid %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
        }
      }
    }

    for (uint16_t bits : kBf16Specials) {
      const __nv_fp4_storage_t out = __nv_cvt_bfloat16raw_to_fp4(__nv_bfloat16_raw{bits}, __NV_E2M1, mode);
      std::printf("bf16_sp %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
    }
    for (uint16_t mid : kBf16Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(mid + delta));
          const __nv_fp4_storage_t out = __nv_cvt_bfloat16raw_to_fp4(__nv_bfloat16_raw{bits}, __NV_E2M1, mode);
          std::printf("bf16_mid %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
        }
      }
    }
  }

  // Exhaustive widening over all 16 valid 4-bit FP4 codes.
  for (unsigned code = 0; code < 16u; ++code) {
    const __nv_fp4_storage_t raw = static_cast<__nv_fp4_storage_t>(code);
    const __half_raw h = __nv_cvt_fp4_to_halfraw(raw, __NV_E2M1);
    const __nv_bfloat16_raw b = __nv_cvt_fp4_to_bf16raw(raw, __NV_E2M1);
    std::printf("widen %02x %04x %04x\n", code, unsigned(h.x), unsigned(b.x));
  }
  return 0;
}
