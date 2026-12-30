// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp8.h UE5M3 free-conversion rounding, saturation, and special-value boundaries.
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

constexpr __nv_saturation_t kSats[2] = {__NV_NOSAT, __NV_SATFINITE};
constexpr const char* kSatNames[2] = {"nosat", "sat"};
constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

// Zero/subnormal lower boundaries (2^-18 midpoint, 2^-17 min subnormal, 2^-14 min normal),
// normal midpoints (1.0, 1.0625, 1.125), FP16-overflowing UE5M3 codes (65536.0 = code 248),
// MAXNORM/overflow boundaries (114688.0 = code 254, 122880.0 midpoint, 131072.0), infinities, and NaNs.
constexpr uint32_t kF32Inputs[] = {
    0x00000000u, 0x80000000u,  // +0.0, -0.0
    0x00000001u, 0x80000001u,  // +min_sub, -min_sub
    0x367FFFFFu, 0xB67FFFFFu,  // 2^-18 - ulp
    0x36800000u, 0xB6800000u,  // 2^-18 (midpoint 0 <-> 1)
    0x36800001u, 0xB6800001u,  // 2^-18 + ulp
    0x37000000u, 0xB7000000u,  // 2^-17 (code 1)
    0x38800000u, 0xB8800000u,  // 2^-14 (code 8, min normal)
    0x3F800000u, 0xBF800000u,  // 1.0
    0x3F880000u, 0xBF880000u,  // 1.0625 (midpoint 1.0 <-> 1.125)
    0x47800000u, 0xC7800000u,  // 65536.0 (code 248)
    0x47E00000u, 0xC7E00000u,  // 114688.0 (code 254, MAXNORM)
    0x47E00001u, 0xC7E00001u,  // 114688.0 + ulp
    0x47EFFFFFu, 0xC7EFFFFFu,  // 122880.0 - ulp
    0x47F00000u, 0xC7F00000u,  // 122880.0 (midpoint 254 <-> 255)
    0x48000000u, 0xC8000000u,  // 131072.0 (overflow)
    0x7F7FFFFFu, 0xFF7FFFFFu,  // FLT_MAX
    0x7F800000u, 0xFF800000u,  // +Inf, -Inf
    0x7FC00000u, 0xFFC00000u,  // +qNaN, -qNaN
    0x7FC12345u, 0xFFC12345u,  // +qNaN payload, -qNaN payload
    0x7F800001u, 0xFF800001u,  // +sNaN, -sNaN
};

constexpr uint64_t kF64Inputs[] = {
    0x0000000000000000ull, 0x8000000000000000ull,  // +0.0, -0.0
    0x0000000000000001ull, 0x8000000000000001ull,  // +min_sub, -min_sub
    0x3ED0000000000000ull, 0xBED0000000000000ull,  // 2^-18
    0x3EE0000000000000ull, 0xBEE0000000000000ull,  // 2^-17
    0x3FF0000000000000ull, 0xBFF0000000000000ull,  // 1.0
    0x3FF1000000000000ull, 0xBFF1000000000000ull,  // 1.0625
    0x40F0000000000000ull, 0xC0F0000000000000ull,  // 65536.0 (code 248)
    0x40FC000000000000ull, 0xC0FC000000000000ull,  // 114688.0 (code 254)
    0x40FC000000000001ull, 0xC0FC000000000001ull,  // 114688.0 + ulp
    0x40FE000000000000ull, 0xC0FE000000000000ull,  // 122880.0
    0x4100000000000000ull, 0xC100000000000000ull,  // 131072.0
    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,  // DBL_MAX
    0x7FF0000000000000ull, 0xFFF0000000000000ull,  // +Inf, -Inf
    0x7FF8000000000000ull, 0xFFF8000000000000ull,  // +qNaN, -qNaN
    0x7FF8000000000001ull, 0xFFF8000000000001ull,  // +qNaN payload, -qNaN payload
    0x7FF0000000000001ull, 0xFFF0000000000001ull,  // +sNaN, -sNaN
};

constexpr uint16_t kF16Inputs[] = {
    0x0000u, 0x8000u,  // +0.0, -0.0
    0x0001u, 0x8001u,  // +min_sub (2^-24), -min_sub
    0x0040u, 0x8040u,  // 2^-18
    0x0080u, 0x8080u,  // 2^-17
    0x0400u, 0x8400u,  // 2^-14
    0x3C00u, 0xBC00u,  // 1.0
    0x3C40u, 0xBC40u,  // 1.0625
    0x7BFFu, 0xFBFFu,  // HALF_MAX (65504.0)
    0x7C00u, 0xFC00u,  // +Inf, -Inf
    0x7E00u, 0xFE00u,  // +qNaN, -qNaN
    0x7E55u, 0xFE55u,  // +qNaN payload, -qNaN payload
    0x7C01u, 0xFC01u,  // +sNaN, -sNaN
};

constexpr uint16_t kBf16Inputs[] = {
    0x0000u, 0x8000u,  // +0.0, -0.0
    0x0001u, 0x8001u,  // +min_sub, -min_sub
    0x3680u, 0xB680u,  // 2^-18
    0x3700u, 0xB700u,  // 2^-17
    0x3F80u, 0xBF80u,  // 1.0
    0x3F88u, 0xBF88u,  // 1.0625
    0x4780u, 0xC780u,  // 65536.0 (code 248)
    0x47E0u, 0xC7E0u,  // 114688.0 (code 254)
    0x47E1u, 0xC7E1u,  // 114688.0 + ulp
    0x47F0u, 0xC7F0u,  // 122880.0
    0x4800u, 0xC800u,  // 131072.0
    0x7F7Fu, 0xFF7Fu,  // BF16_MAX
    0x7F80u, 0xFF80u,  // +Inf, -Inf
    0x7FC0u, 0xFFC0u,  // +qNaN, -qNaN
    0x7FC5u, 0xFFC5u,  // +qNaN payload, -qNaN payload
    0x7F81u, 0xFF81u,  // +sNaN, -sNaN
};

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];
    for (int mi = 0; mi < 4; ++mi) {
      const auto mode = kModes[mi];
      const char* mname = kModeNames[mi];

      for (uint32_t bits : kF32Inputs) {
        const __nv_fp8_storage_t out = __nv_cvt_float_to_ue5m3(f32_from_bits(bits), sat, mode);
        std::printf("f32 %s %s %08x %02x\n", sname, mname, bits, unsigned(out));
      }
      for (uint64_t bits : kF64Inputs) {
        const __nv_fp8_storage_t out = __nv_cvt_double_to_ue5m3(f64_from_bits(bits), sat, mode);
        std::printf("f64 %s %s %016llx %02x\n", sname, mname, static_cast<unsigned long long>(bits), unsigned(out));
      }
      for (uint16_t bits : kF16Inputs) {
        const __nv_fp8_storage_t out = __nv_cvt_halfraw_to_ue5m3(__half_raw{bits}, sat, mode);
        std::printf("f16 %s %s %04x %02x\n", sname, mname, unsigned(bits), unsigned(out));
      }
      for (uint16_t bits : kBf16Inputs) {
        const __nv_fp8_storage_t out = __nv_cvt_bfloat16raw_to_ue5m3(__nv_bfloat16_raw{bits}, sat, mode);
        std::printf("bf16 %s %s %04x %02x\n", sname, mname, unsigned(bits), unsigned(out));
      }
    }
  }

  // Exhaustive widening over all 256 UE5M3 codes (248..254 overflow halfraw to 0x7C00; 255 -> 0x7FFF NaN).
  for (unsigned code = 0; code < 256u; ++code) {
    const __nv_fp8_storage_t raw = static_cast<__nv_fp8_storage_t>(code);
    const __half_raw h = __nv_cvt_ue5m3_to_halfraw(raw);
    const __nv_bfloat16_raw b = __nv_cvt_ue5m3_to_bf16raw(raw);
    std::printf("widen %02x %04x %04x\n", code, unsigned(h.x), unsigned(b.x));
  }
  return 0;
}
