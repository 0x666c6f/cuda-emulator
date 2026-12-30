// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp6.h E3M2 free-conversion halfway-neighbor and saturation boundaries.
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

constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

// E3M2 regime midpoints & MAXNORM saturation boundary (each tested at val-1 ULP, val, val+1 ULP in both signs):
// - 0.03125 (0x00 even <-> 0x01 odd, subnormal lower midpoint)
// - 0.21875 (0x03 odd <-> 0x04 even, subnormal -> normal transition)
// - 0.28125 (0x04 even <-> 0x05 odd)
// - 0.5625  (0x08 even <-> 0x09 odd)
// - 1.125   (0x0C even <-> 0x0D odd)
// - 1.875   (0x0F odd <-> 0x10 even)
// - 3.75    (0x13 odd <-> 0x14 even)
// - 7.5     (0x17 odd <-> 0x18 even)
// - 15.0    (0x1B odd <-> 0x1C even)
// - 26.0    (0x1E even <-> 0x1F odd MAXNORM)
// - 28.0    (0x1F MAXNORM saturation boundary)
constexpr uint32_t kF32Bounds[] = {
    0x3D000000u,  // 0.03125
    0x3E600000u,  // 0.21875
    0x3E900000u,  // 0.28125
    0x3F100000u,  // 0.5625
    0x3F900000u,  // 1.125
    0x3FF00000u,  // 1.875
    0x40700000u,  // 3.75
    0x40F00000u,  // 7.5
    0x41700000u,  // 15.0
    0x41D00000u,  // 26.0
    0x41E00000u,  // 28.0 (MAXNORM)
};

constexpr uint64_t kF64Bounds[] = {
    0x3FA0000000000000ull,  // 0.03125
    0x3FCC000000000000ull,  // 0.21875
    0x3FD2000000000000ull,  // 0.28125
    0x3FE2000000000000ull,  // 0.5625
    0x3FF2000000000000ull,  // 1.125
    0x3FFE000000000000ull,  // 1.875
    0x400E000000000000ull,  // 3.75
    0x401E000000000000ull,  // 7.5
    0x402E000000000000ull,  // 15.0
    0x403A000000000000ull,  // 26.0
    0x403C000000000000ull,  // 28.0
};

constexpr uint16_t kF16Bounds[] = {
    0x2800u,  // 0.03125
    0x3300u,  // 0.21875
    0x3480u,  // 0.28125
    0x3880u,  // 0.5625
    0x3C80u,  // 1.125
    0x3F80u,  // 1.875
    0x4380u,  // 3.75
    0x4780u,  // 7.5
    0x4B80u,  // 15.0
    0x4E80u,  // 26.0
    0x4F00u,  // 28.0
};

constexpr uint16_t kBf16Bounds[] = {
    0x3D00u,  // 0.03125
    0x3E60u,  // 0.21875
    0x3E90u,  // 0.28125
    0x3F10u,  // 0.5625
    0x3F90u,  // 1.125
    0x3FF0u,  // 1.875
    0x4070u,  // 3.75
    0x40F0u,  // 7.5
    0x4170u,  // 15.0
    0x41D0u,  // 26.0
    0x41E0u,  // 28.0
};

}  // namespace

int main() {
  for (int mi = 0; mi < 4; ++mi) {
    const auto mode = kModes[mi];
    const char* mname = kModeNames[mi];

    for (uint32_t b : kF32Bounds) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint32_t sign : {0u, 0x80000000u}) {
          const uint32_t bits = sign | (b + static_cast<uint32_t>(delta));
          const __nv_fp6_storage_t out = __nv_cvt_float_to_fp6(f32_from_bits(bits), __NV_E3M2, mode);
          std::printf("f32 %s %08x %02x\n", mname, bits, unsigned(out));
        }
      }
    }

    for (uint64_t b : kF64Bounds) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint64_t sign : {0ull, 0x8000000000000000ull}) {
          const uint64_t bits = sign | (b + static_cast<uint64_t>(static_cast<int64_t>(delta)));
          const __nv_fp6_storage_t out = __nv_cvt_double_to_fp6(f64_from_bits(bits), __NV_E3M2, mode);
          std::printf("f64 %s %016llx %02x\n", mname, static_cast<unsigned long long>(bits), unsigned(out));
        }
      }
    }

    for (uint16_t b : kF16Bounds) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(b + delta));
          const __nv_fp6_storage_t out = __nv_cvt_halfraw_to_fp6(__half_raw{bits}, __NV_E3M2, mode);
          std::printf("f16 %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
        }
      }
    }

    for (uint16_t b : kBf16Bounds) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(b + delta));
          const __nv_fp6_storage_t out = __nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw{bits}, __NV_E3M2, mode);
          std::printf("bf16 %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
        }
      }
    }
  }

  // Exhaustive widening over all 64 valid 6-bit E3M2 codes.
  for (unsigned code = 0; code < 64u; ++code) {
    const __nv_fp6_storage_t raw = static_cast<__nv_fp6_storage_t>(code);
    const __half_raw h = __nv_cvt_fp6_to_halfraw(raw, __NV_E3M2);
    const __nv_bfloat16_raw b = __nv_cvt_fp6_to_bf16raw(raw, __NV_E3M2);
    std::printf("widen %02x %04x %04x\n", code, unsigned(h.x), unsigned(b.x));
  }
  return 0;
}
