// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp8.h E5M2 free-conversion rounding and saturation boundaries.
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

// E5M2 tie-to-even midpoints (each tested at mid-1 ULP, mid, mid+1 ULP in both signs):
// - 2^-17 (0x00 even <-> 0x01 odd)
// - 7*2^-17 (0x03 odd <-> 0x04 even, subnormal -> normal)
// - 1.125 (0x3C even <-> 0x3D odd)
// - 1.375 (0x3D odd <-> 0x3E even)
// - 1.875 (0x3F odd <-> 0x40 even)
// - 61440.0 (0x7B odd MAXNORM <-> 0x7C even Inf saturation cliff!)
constexpr uint32_t kF32Midpoints[] = {
    0x37000000u,  // 2^-17
    0x37E00000u,  // 7*2^-17
    0x3F900000u,  // 1.125
    0x3FB00000u,  // 1.375
    0x3FF00000u,  // 1.875
    0x47700000u,  // 61440.0 (saturation cliff)
};

constexpr uint64_t kF64Midpoints[] = {
    0x3EE0000000000000ull,  // 2^-17
    0x3EFC000000000000ull,  // 7*2^-17
    0x3FF2000000000000ull,  // 1.125
    0x3FF6000000000000ull,  // 1.375
    0x3FFE000000000000ull,  // 1.875
    0x40EE000000000000ull,  // 61440.0
};

constexpr uint16_t kF16Midpoints[] = {
    0x0080u,  // 2^-17
    0x0380u,  // 7*2^-17
    0x3C80u,  // 1.125
    0x3D80u,  // 1.375
    0x3F80u,  // 1.875
    0x7B80u,  // 61440.0
};

constexpr uint16_t kBf16Midpoints[] = {
    0x3700u,  // 2^-17
    0x37E0u,  // 7*2^-17
    0x3F90u,  // 1.125
    0x3FB0u,  // 1.375
    0x3FF0u,  // 1.875
    0x4770u,  // 61440.0
};

constexpr uint32_t kF32Extras[] = {
    0x47600000u, 0xC7600000u,  // ±57344.0 (MAXNORM)
    0x47800000u, 0xC7800000u,  // ±65536.0
    0x7F7FFFFFu, 0xFF7FFFFFu,  // ±FLT_MAX
    0x7F800000u, 0xFF800000u,  // ±Inf
};

constexpr uint64_t kF64Extras[] = {
    0x40EC000000000000ull, 0xC0EC000000000000ull,  // ±57344.0
    0x40F0000000000000ull, 0xC0F0000000000000ull,  // ±65536.0
    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,  // ±DBL_MAX
    0x7FF0000000000000ull, 0xFFF0000000000000ull,  // ±Inf
};

constexpr uint16_t kF16Extras[] = {
    0x7B00u, 0xFB00u,  // ±57344.0
    0x7BFFu, 0xFBFFu,  // ±HALF_MAX (65504.0)
    0x7C00u, 0xFC00u,  // ±Inf
};

constexpr uint16_t kBf16Extras[] = {
    0x4760u, 0xC760u,  // ±57344.0
    0x4780u, 0xC780u,  // ±65536.0
    0x7F7Fu, 0xFF7Fu,  // ±BF16_MAX
    0x7F80u, 0xFF80u,  // ±Inf
};

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];

    for (uint32_t mid : kF32Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint32_t sign : {0u, 0x80000000u}) {
          const uint32_t bits = sign | (mid + static_cast<uint32_t>(delta));
          const __nv_fp8_storage_t out = __nv_cvt_float_to_fp8(f32_from_bits(bits), sat, __NV_E5M2);
          std::printf("f32_mid %s %08x %02x\n", sname, bits, unsigned(out));
        }
      }
    }
    for (uint32_t bits : kF32Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_float_to_fp8(f32_from_bits(bits), sat, __NV_E5M2);
      std::printf("f32_ex %s %08x %02x\n", sname, bits, unsigned(out));
    }

    for (uint64_t mid : kF64Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint64_t sign : {0ull, 0x8000000000000000ull}) {
          const uint64_t bits = sign | (mid + static_cast<uint64_t>(static_cast<int64_t>(delta)));
          const __nv_fp8_storage_t out = __nv_cvt_double_to_fp8(f64_from_bits(bits), sat, __NV_E5M2);
          std::printf("f64_mid %s %016llx %02x\n", sname, static_cast<unsigned long long>(bits), unsigned(out));
        }
      }
    }
    for (uint64_t bits : kF64Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_double_to_fp8(f64_from_bits(bits), sat, __NV_E5M2);
      std::printf("f64_ex %s %016llx %02x\n", sname, static_cast<unsigned long long>(bits), unsigned(out));
    }

    for (uint16_t mid : kF16Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(mid + delta));
          const __nv_fp8_storage_t out = __nv_cvt_halfraw_to_fp8(__half_raw{bits}, sat, __NV_E5M2);
          std::printf("f16_mid %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
        }
      }
    }
    for (uint16_t bits : kF16Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_halfraw_to_fp8(__half_raw{bits}, sat, __NV_E5M2);
      std::printf("f16_ex %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
    }

    for (uint16_t mid : kBf16Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(mid + delta));
          const __nv_fp8_storage_t out = __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{bits}, sat, __NV_E5M2);
          std::printf("bf16_mid %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
        }
      }
    }
    for (uint16_t bits : kBf16Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{bits}, sat, __NV_E5M2);
      std::printf("bf16_ex %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
    }
  }

  // Exhaustive widening over all 256 E5M2 codes.
  for (unsigned code = 0; code < 256u; ++code) {
    const __nv_fp8_storage_t raw = static_cast<__nv_fp8_storage_t>(code);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(raw, __NV_E5M2);
    const __nv_bfloat16_raw b = __nv_cvt_fp8_to_bf16raw(raw, __NV_E5M2);
    std::printf("widen %02x %04x %04x\n", code, unsigned(h.x), unsigned(b.x));
  }
  return 0;
}
