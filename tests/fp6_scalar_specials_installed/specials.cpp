// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp6.h signed-zero and special-value conversions.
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

constexpr __nv_fp6_interpretation_t kKinds[2] = {__NV_E2M3, __NV_E3M2};
constexpr const char* kKindNames[2] = {"e2m3", "e3m2"};
constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

// Representative signed zeros, underflowing subnormals, boundary/saturation values,
// infinities, and signed qNaN/sNaN payloads.
constexpr uint32_t kF32Inputs[] = {
    0x00000000u,  // +0.0
    0x80000000u,  // -0.0
    0x00000001u,  // +min subnormal
    0x80000001u,  // -min subnormal
    0x3B800000u,  // +2^-8 (underflow boundary)
    0xBB800000u,  // -2^-8
    0x3D800000u,  // +0.0625 (E2M3 min subnormal / 2)
    0xBD800000u,  // -0.0625
    0x3E000000u,  // +0.125 (E2M3 min subnormal)
    0xBE000000u,  // -0.125
    0x3E800000u,  // +0.25 (E3M2 min subnormal)
    0xBE800000u,  // -0.25
    0x40F00000u,  // +7.5 (E2M3 MAXNORM)
    0xC0F00000u,  // -7.5
    0x40F80000u,  // +7.75 (E2M3 overflow)
    0xC0F80000u,  // -7.75
    0x41E00000u,  // +28.0 (E3M2 MAXNORM)
    0xC1E00000u,  // -28.0
    0x41F00000u,  // +30.0 (E3M2 overflow)
    0xC1F00000u,  // -30.0
    0x7F7FFFFFu,  // +FLT_MAX
    0xFF7FFFFFu,  // -FLT_MAX
    0x7F800000u,  // +Inf
    0xFF800000u,  // -Inf
    0x7FC00000u,  // +qNaN canonical
    0xFFC00000u,  // -qNaN canonical
    0x7FC12345u,  // +qNaN payload
    0xFFC12345u,  // -qNaN payload
    0x7F800001u,  // +sNaN
    0xFF800001u,  // -sNaN
};

constexpr uint64_t kF64Inputs[] = {
    0x0000000000000000ull,  // +0.0
    0x8000000000000000ull,  // -0.0
    0x0000000000000001ull,  // +min subnormal
    0x8000000000000001ull,  // -min subnormal
    0x3FB0000000000000ull,  // +0.0625
    0xBFB0000000000000ull,  // -0.0625
    0x3FC0000000000000ull,  // +0.125
    0xBFC0000000000000ull,  // -0.125
    0x3FD0000000000000ull,  // +0.25
    0xBFD0000000000000ull,  // -0.25
    0x401E000000000000ull,  // +7.5 (E2M3 MAXNORM)
    0xC01E000000000000ull,  // -7.5
    0x401F000000000000ull,  // +7.75 (E2M3 overflow)
    0xC01F000000000000ull,  // -7.75
    0x403C000000000000ull,  // +28.0 (E3M2 MAXNORM)
    0xC03C000000000000ull,  // -28.0
    0x403E000000000000ull,  // +30.0 (E3M2 overflow)
    0xC03E000000000000ull,  // -30.0
    0x7FEFFFFFFFFFFFFFull,  // +DBL_MAX
    0xFFEFFFFFFFFFFFFFull,  // -DBL_MAX
    0x7FF0000000000000ull,  // +Inf
    0xFFF0000000000000ull,  // -Inf
    0x7FF8000000000000ull,  // +qNaN canonical
    0xFFF8000000000000ull,  // -qNaN canonical
    0x7FF8000000000001ull,  // +qNaN payload
    0xFFF8000000000001ull,  // -qNaN payload
    0x7FF0000000000001ull,  // +sNaN
    0xFFF0000000000001ull,  // -sNaN
};

constexpr uint16_t kF16Inputs[] = {
    0x0000u,  // +0.0
    0x8000u,  // -0.0
    0x0001u,  // +min subnormal
    0x8001u,  // -min subnormal
    0x2C00u,  // +0.0625
    0xAC00u,  // -0.0625
    0x3000u,  // +0.125
    0xB000u,  // -0.125
    0x3400u,  // +0.25
    0xB400u,  // -0.25
    0x4780u,  // +7.5
    0xC780u,  // -7.5
    0x47C0u,  // +7.75
    0xC7C0u,  // -7.75
    0x4F00u,  // +28.0
    0xCF00u,  // -28.0
    0x4F80u,  // +30.0
    0xCF80u,  // -30.0
    0x7BFFu,  // +HALF_MAX
    0xFBFFu,  // -HALF_MAX
    0x7C00u,  // +Inf
    0xFC00u,  // -Inf
    0x7E00u,  // +qNaN canonical
    0xFE00u,  // -qNaN canonical
    0x7E55u,  // +qNaN payload
    0xFE55u,  // -qNaN payload
    0x7C01u,  // +sNaN
    0xFC01u,  // -sNaN
};

constexpr uint16_t kBf16Inputs[] = {
    0x0000u,  // +0.0
    0x8000u,  // -0.0
    0x0001u,  // +min subnormal
    0x8001u,  // -min subnormal
    0x3D80u,  // +0.0625
    0xBD80u,  // -0.0625
    0x3E00u,  // +0.125
    0xBE00u,  // -0.125
    0x3E80u,  // +0.25
    0xBE80u,  // -0.25
    0x40F0u,  // +7.5
    0xC0F0u,  // -7.5
    0x40F8u,  // +7.75
    0xC0F8u,  // -7.75
    0x41E0u,  // +28.0
    0xC1E0u,  // -28.0
    0x41F0u,  // +30.0
    0xC1F0u,  // -30.0
    0x7F7Fu,  // +BF16_MAX
    0xFF7Fu,  // -BF16_MAX
    0x7F80u,  // +Inf
    0xFF80u,  // -Inf
    0x7FC0u,  // +qNaN canonical
    0xFFC0u,  // -qNaN canonical
    0x7FC5u,  // +qNaN payload
    0xFFC5u,  // -qNaN payload
    0x7F81u,  // +sNaN
    0xFF81u,  // -sNaN
};

}  // namespace

int main() {
  for (int ki = 0; ki < 2; ++ki) {
    const auto kind = kKinds[ki];
    const char* kname = kKindNames[ki];
    for (int mi = 0; mi < 4; ++mi) {
      const auto mode = kModes[mi];
      const char* mname = kModeNames[mi];

      for (uint32_t bits : kF32Inputs) {
        const __nv_fp6_storage_t out = __nv_cvt_float_to_fp6(f32_from_bits(bits), kind, mode);
        std::printf("f32 %s %s %08x %02x\n", kname, mname, bits, unsigned(out));
      }
      for (uint64_t bits : kF64Inputs) {
        const __nv_fp6_storage_t out = __nv_cvt_double_to_fp6(f64_from_bits(bits), kind, mode);
        std::printf("f64 %s %s %016llx %02x\n", kname, mname, static_cast<unsigned long long>(bits), unsigned(out));
      }
      for (uint16_t bits : kF16Inputs) {
        const __half_raw in{bits};
        const __nv_fp6_storage_t out = __nv_cvt_halfraw_to_fp6(in, kind, mode);
        std::printf("f16 %s %s %04x %02x\n", kname, mname, unsigned(bits), unsigned(out));
      }
      for (uint16_t bits : kBf16Inputs) {
        const __nv_bfloat16_raw in{bits};
        const __nv_fp6_storage_t out = __nv_cvt_bfloat16raw_to_fp6(in, kind, mode);
        std::printf("bf16 %s %s %04x %02x\n", kname, mname, unsigned(bits), unsigned(out));
      }
    }

    // All 64 valid 6-bit FP6 codes widened to halfraw and bf16raw.
    for (unsigned code = 0; code < 64u; ++code) {
      const __nv_fp6_storage_t raw = static_cast<__nv_fp6_storage_t>(code);
      const __half_raw h = __nv_cvt_fp6_to_halfraw(raw, kind);
      const __nv_bfloat16_raw b = __nv_cvt_fp6_to_bf16raw(raw, kind);
      std::printf("widen %s %02x %04x %04x\n", kname, code, unsigned(h.x), unsigned(b.x));
    }
  }
  return 0;
}
