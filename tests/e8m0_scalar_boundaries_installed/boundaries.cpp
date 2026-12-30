// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp8.h E8M0 free-conversion rounding, saturation, and special-value boundaries.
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

// Lower subnormal/midpoint boundaries (2^-127, 3*2^-128, 2^-126), normal midpoints (1.0, 1.5, 2.0),
// upper saturation boundaries (2^127, 1.5*2^127, FLT_MAX), infinities, and signed qNaN/sNaN payloads.
constexpr uint32_t kF32Inputs[] = {
    0x00000000u, 0x80000000u,  // +0.0, -0.0
    0x00000001u, 0x80000001u,  // +min_sub, -min_sub
    0x003FFFFFu, 0x803FFFFFu,  // 2^-127 - ulp
    0x00400000u, 0x80400000u,  // 2^-127 (code 0)
    0x00400001u, 0x80400001u,  // 2^-127 + ulp
    0x005FFFFFu, 0x805FFFFFu,  // 3*2^-128 - ulp
    0x00600000u, 0x80600000u,  // 3*2^-128 (exact midpoint 0 <-> 1)
    0x00600001u, 0x80600001u,  // 3*2^-128 + ulp
    0x00800000u, 0x80800000u,  // 2^-126 (code 1)
    0x3F800000u, 0xBF800000u,  // 1.0 (code 127)
    0x3F800001u, 0xBF800001u,  // 1.0 + ulp
    0x3FBFFFFFu, 0xBFBFFFFFu,  // 1.5 - ulp
    0x3FC00000u, 0xBFC00000u,  // 1.5 (exact midpoint 127 <-> 128)
    0x3FC00001u, 0xBFC00001u,  // 1.5 + ulp
    0x40000000u, 0xC0000000u,  // 2.0 (code 128)
    0x7F000000u, 0xFF000000u,  // 2^127 (code 254)
    0x7F000001u, 0xFF000001u,  // 2^127 + ulp
    0x7F3FFFFFu, 0xFF3FFFFFu,  // 1.5*2^127 - ulp
    0x7F400000u, 0xFF400000u,  // 1.5*2^127 (exact midpoint 254 <-> 255)
    0x7F7FFFFFu, 0xFF7FFFFFu,  // FLT_MAX
    0x7F800000u, 0xFF800000u,  // +Inf, -Inf
    0x7FC00000u, 0xFFC00000u,  // +qNaN, -qNaN
    0x7FC12345u, 0xFFC12345u,  // +qNaN payload, -qNaN payload
    0x7F800001u, 0xFF800001u,  // +sNaN, -sNaN
};

constexpr uint64_t kF64Inputs[] = {
    0x0000000000000000ull, 0x8000000000000000ull,  // +0.0, -0.0
    0x0000000000000001ull, 0x8000000000000001ull,  // +min_sub, -min_sub
    0x37F0000000000000ull, 0xB7F0000000000000ull,  // 2^-128 (below code 0)
    0x3800000000000000ull, 0xB800000000000000ull,  // 2^-127 (code 0)
    0x3800000000000001ull, 0xB800000000000001ull,  // 2^-127 + ulp
    0x3807FFFFFFFFFFFFull, 0xB807FFFFFFFFFFFFull,  // 3*2^-128 - ulp
    0x3808000000000000ull, 0xB808000000000000ull,  // 3*2^-128 (exact midpoint 0 <-> 1)
    0x3810000000000000ull, 0xB810000000000000ull,  // 2^-126 (code 1)
    0x3FF0000000000000ull, 0xBFF0000000000000ull,  // 1.0
    0x3FF0000000000001ull, 0xBFF0000000000001ull,  // 1.0 + ulp
    0x3FF7FFFFFFFFFFFFull, 0xBFF7FFFFFFFFFFFFull,  // 1.5 - ulp
    0x3FF8000000000000ull, 0xBFF8000000000000ull,  // 1.5
    0x47E0000000000000ull, 0xC7E0000000000000ull,  // 2^127 (code 254)
    0x47E0000000000001ull, 0xC7E0000000000001ull,  // 2^127 + ulp
    0x47E8000000000000ull, 0xC7E8000000000000ull,  // 1.5*2^127
    0x47F0000000000000ull, 0xC7F0000000000000ull,  // 2^128 (above code 254)
    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,  // DBL_MAX
    0x7FF0000000000000ull, 0xFFF0000000000000ull,  // +Inf, -Inf
    0x7FF8000000000000ull, 0xFFF8000000000000ull,  // +qNaN, -qNaN
    0x7FF8000000000001ull, 0xFFF8000000000001ull,  // +qNaN payload, -qNaN payload
    0x7FF0000000000001ull, 0xFFF0000000000001ull,  // +sNaN, -sNaN
};

constexpr uint16_t kBf16Inputs[] = {
    0x0000u, 0x8000u,  // +0.0, -0.0
    0x0001u, 0x8001u,  // +min_sub, -min_sub
    0x003Fu, 0x803Fu,  // 2^-127 - ulp
    0x0040u, 0x8040u,  // 2^-127 (code 0)
    0x0041u, 0x8041u,  // 2^-127 + ulp
    0x005Fu, 0x805Fu,  // 3*2^-128 - ulp
    0x0060u, 0x8060u,  // 3*2^-128 (exact midpoint 0 <-> 1)
    0x0061u, 0x8061u,  // 3*2^-128 + ulp
    0x0080u, 0x8080u,  // 2^-126 (code 1)
    0x3F80u, 0xBF80u,  // 1.0
    0x3F81u, 0xBF81u,  // 1.0 + ulp
    0x3FBFu, 0xBFBFu,  // 1.5 - ulp
    0x3FC0u, 0xBFC0u,  // 1.5
    0x3FC1u, 0xBFC1u,  // 1.5 + ulp
    0x7F00u, 0xFF00u,  // 2^127 (code 254)
    0x7F01u, 0xFF01u,  // 2^127 + ulp
    0x7F3Fu, 0xFF3Fu,  // 1.5*2^127 - ulp
    0x7F40u, 0xFF40u,  // 1.5*2^127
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
        const __nv_fp8_storage_t out = __nv_cvt_float_to_e8m0(f32_from_bits(bits), sat, mode);
        std::printf("f32 %s %s %08x %02x\n", sname, mname, bits, unsigned(out));
      }
      for (uint64_t bits : kF64Inputs) {
        const __nv_fp8_storage_t out = __nv_cvt_double_to_e8m0(f64_from_bits(bits), sat, mode);
        std::printf("f64 %s %s %016llx %02x\n", sname, mname, static_cast<unsigned long long>(bits), unsigned(out));
      }
      for (uint16_t bits : kBf16Inputs) {
        const __nv_fp8_storage_t out = __nv_cvt_bfloat16raw_to_e8m0(__nv_bfloat16_raw{bits}, sat, mode);
        std::printf("bf16 %s %s %04x %02x\n", sname, mname, unsigned(bits), unsigned(out));
      }
    }
  }

  // Exhaustive widening over all 256 E8M0 codes (0x00 -> 0x0040 subnormal, 0xFF -> 0x7FFF NaN).
  for (unsigned code = 0; code < 256u; ++code) {
    const __nv_bfloat16_raw b = __nv_cvt_e8m0_to_bf16raw(static_cast<__nv_fp8_storage_t>(code));
    std::printf("widen %02x %04x\n", code, unsigned(b.x));
  }
  return 0;
}
