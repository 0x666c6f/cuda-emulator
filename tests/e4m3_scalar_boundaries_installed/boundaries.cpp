// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp8.h E4M3 free-conversion rounding and saturation boundaries.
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

// E4M3 tie-to-even midpoints (each tested at mid-1 ULP, mid, mid+1 ULP in both signs):
// - 2^-10 = 0.0009765625 (0x00 even <-> 0x01 odd)
// - 15*2^-10 = 0.0146484375 (0x07 odd <-> 0x08 even, subnormal -> normal)
// - 1.0625 (0x38 even <-> 0x39 odd)
// - 1.1875 (0x39 odd <-> 0x3A even)
// - 1.9375 (0x3F odd <-> 0x40 even)
// - 464.0 (0x7E even MAXNORM <-> 0x7F overflow/NaN cliff!)
constexpr uint32_t kF32Midpoints[] = {
    0x3A800000u,  // 2^-10
    0x3C700000u,  // 15*2^-10
    0x3F880000u,  // 1.0625
    0x3F980000u,  // 1.1875
    0x3FF80000u,  // 1.9375
    0x43E80000u,  // 464.0 (saturation cliff)
};

constexpr uint64_t kF64Midpoints[] = {
    0x3F50000000000000ull,  // 2^-10
    0x3F8E000000000000ull,  // 15*2^-10
    0x3FF1000000000000ull,  // 1.0625
    0x3FF3000000000000ull,  // 1.1875
    0x3FFF000000000000ull,  // 1.9375
    0x407D000000000000ull,  // 464.0
};

constexpr uint16_t kF16Midpoints[] = {
    0x1400u,  // 2^-10
    0x2380u,  // 15*2^-10
    0x3C40u,  // 1.0625
    0x3CC0u,  // 1.1875
    0x3FC0u,  // 1.9375
    0x5F40u,  // 464.0
};

constexpr uint16_t kBf16Midpoints[] = {
    0x3A80u,  // 2^-10
    0x3C70u,  // 15*2^-10
    0x3F88u,  // 1.0625
    0x3F98u,  // 1.1875
    0x3FF8u,  // 1.9375
    0x43E8u,  // 464.0
};

constexpr uint32_t kF32Extras[] = {
    0x43E00000u, 0xC3E00000u,  // ±448.0 (MAXNORM)
    0x43F00000u, 0xC3F00000u,  // ±480.0
    0x44000000u, 0xC4000000u,  // ±512.0
    0x7F7FFFFFu, 0xFF7FFFFFu,  // ±FLT_MAX
    0x7F800000u, 0xFF800000u,  // ±Inf
};

constexpr uint64_t kF64Extras[] = {
    0x407C000000000000ull, 0xC07C000000000000ull,  // ±448.0
    0x407E000000000000ull, 0xC07E000000000000ull,  // ±480.0
    0x4080000000000000ull, 0xC080000000000000ull,  // ±512.0
    0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,  // ±DBL_MAX
    0x7FF0000000000000ull, 0xFFF0000000000000ull,  // ±Inf
};

constexpr uint16_t kF16Extras[] = {
    0x5F00u, 0xDF00u,  // ±448.0
    0x5F80u, 0xDF80u,  // ±480.0
    0x6000u, 0xE000u,  // ±512.0
    0x7BFFu, 0xFBFFu,  // ±HALF_MAX
    0x7C00u, 0xFC00u,  // ±Inf
};

constexpr uint16_t kBf16Extras[] = {
    0x43E0u, 0xC3E0u,  // ±448.0
    0x43F0u, 0xC3F0u,  // ±480.0
    0x4400u, 0xC400u,  // ±512.0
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
          const __nv_fp8_storage_t out = __nv_cvt_float_to_fp8(f32_from_bits(bits), sat, __NV_E4M3);
          std::printf("f32_mid %s %08x %02x\n", sname, bits, unsigned(out));
        }
      }
    }
    for (uint32_t bits : kF32Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_float_to_fp8(f32_from_bits(bits), sat, __NV_E4M3);
      std::printf("f32_ex %s %08x %02x\n", sname, bits, unsigned(out));
    }

    for (uint64_t mid : kF64Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint64_t sign : {0ull, 0x8000000000000000ull}) {
          const uint64_t bits = sign | (mid + static_cast<uint64_t>(static_cast<int64_t>(delta)));
          const __nv_fp8_storage_t out = __nv_cvt_double_to_fp8(f64_from_bits(bits), sat, __NV_E4M3);
          std::printf("f64_mid %s %016llx %02x\n", sname, static_cast<unsigned long long>(bits), unsigned(out));
        }
      }
    }
    for (uint64_t bits : kF64Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_double_to_fp8(f64_from_bits(bits), sat, __NV_E4M3);
      std::printf("f64_ex %s %016llx %02x\n", sname, static_cast<unsigned long long>(bits), unsigned(out));
    }

    for (uint16_t mid : kF16Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(mid + delta));
          const __nv_fp8_storage_t out = __nv_cvt_halfraw_to_fp8(__half_raw{bits}, sat, __NV_E4M3);
          std::printf("f16_mid %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
        }
      }
    }
    for (uint16_t bits : kF16Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_halfraw_to_fp8(__half_raw{bits}, sat, __NV_E4M3);
      std::printf("f16_ex %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
    }

    for (uint16_t mid : kBf16Midpoints) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(mid + delta));
          const __nv_fp8_storage_t out = __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{bits}, sat, __NV_E4M3);
          std::printf("bf16_mid %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
        }
      }
    }
    for (uint16_t bits : kBf16Extras) {
      const __nv_fp8_storage_t out = __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{bits}, sat, __NV_E4M3);
      std::printf("bf16_ex %s %04x %02x\n", sname, unsigned(bits), unsigned(out));
    }
  }

  // Exhaustive widening over all 256 E4M3 codes.
  for (unsigned code = 0; code < 256u; ++code) {
    const __nv_fp8_storage_t raw = static_cast<__nv_fp8_storage_t>(code);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(raw, __NV_E4M3);
    const __nv_bfloat16_raw b = __nv_cvt_fp8_to_bf16raw(raw, __NV_E4M3);
    std::printf("widen %02x %04x %04x\n", code, unsigned(h.x), unsigned(b.x));
  }
  return 0;
}
