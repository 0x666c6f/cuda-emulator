// SPDX-License-Identifier: Apache-2.0
// Standalone consumer for scalar cuda_fp6.h E2M3 free-conversion halfway-neighbor and saturation boundaries.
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

// E2M3 regime midpoints & MAXNORM saturation boundary (each tested at val-1 ULP, val, val+1 ULP in both signs):
// - 0.0625 (0x00 even <-> 0x01 odd, subnormal lower midpoint)
// - 0.9375 (0x07 odd <-> 0x08 even, subnormal -> normal transition)
// - 1.0625 (0x08 even <-> 0x09 odd)
// - 1.1875 (0x09 odd <-> 0x0A even)
// - 1.9375 (0x0F odd <-> 0x10 even)
// - 2.125  (0x10 even <-> 0x11 odd)
// - 3.875  (0x17 odd <-> 0x18 even)
// - 4.25   (0x18 even <-> 0x19 odd)
// - 7.25   (0x1E even <-> 0x1F odd MAXNORM)
// - 7.5    (0x1F MAXNORM saturation boundary)
constexpr uint32_t kF32Bounds[] = {
    0x3D800000u,  // 0.0625
    0x3F700000u,  // 0.9375
    0x3F880000u,  // 1.0625
    0x3F980000u,  // 1.1875
    0x3FF80000u,  // 1.9375
    0x40080000u,  // 2.125
    0x40780000u,  // 3.875
    0x40880000u,  // 4.25
    0x40E80000u,  // 7.25
    0x40F00000u,  // 7.5 (MAXNORM)
};

constexpr uint64_t kF64Bounds[] = {
    0x3FB0000000000000ull,  // 0.0625
    0x3FEE000000000000ull,  // 0.9375
    0x3FF1000000000000ull,  // 1.0625
    0x3FF3000000000000ull,  // 1.1875
    0x3FFF000000000000ull,  // 1.9375
    0x4001000000000000ull,  // 2.125
    0x400F000000000000ull,  // 3.875
    0x4011000000000000ull,  // 4.25
    0x401D000000000000ull,  // 7.25
    0x401E000000000000ull,  // 7.5
};

constexpr uint16_t kF16Bounds[] = {
    0x2C00u,  // 0.0625
    0x3B80u,  // 0.9375
    0x3C40u,  // 1.0625
    0x3CC0u,  // 1.1875
    0x3FC0u,  // 1.9375
    0x4040u,  // 2.125
    0x43C0u,  // 3.875
    0x4440u,  // 4.25
    0x4740u,  // 7.25
    0x4780u,  // 7.5
};

constexpr uint16_t kBf16Bounds[] = {
    0x3D80u,  // 0.0625
    0x3F70u,  // 0.9375
    0x3F88u,  // 1.0625
    0x3F98u,  // 1.1875
    0x3FF8u,  // 1.9375
    0x4008u,  // 2.125
    0x4078u,  // 3.875
    0x4088u,  // 4.25
    0x40E8u,  // 7.25
    0x40F0u,  // 7.5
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
          const __nv_fp6_storage_t out = __nv_cvt_float_to_fp6(f32_from_bits(bits), __NV_E2M3, mode);
          std::printf("f32 %s %08x %02x\n", mname, bits, unsigned(out));
        }
      }
    }

    for (uint64_t b : kF64Bounds) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint64_t sign : {0ull, 0x8000000000000000ull}) {
          const uint64_t bits = sign | (b + static_cast<uint64_t>(static_cast<int64_t>(delta)));
          const __nv_fp6_storage_t out = __nv_cvt_double_to_fp6(f64_from_bits(bits), __NV_E2M3, mode);
          std::printf("f64 %s %016llx %02x\n", mname, static_cast<unsigned long long>(bits), unsigned(out));
        }
      }
    }

    for (uint16_t b : kF16Bounds) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(b + delta));
          const __nv_fp6_storage_t out = __nv_cvt_halfraw_to_fp6(__half_raw{bits}, __NV_E2M3, mode);
          std::printf("f16 %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
        }
      }
    }

    for (uint16_t b : kBf16Bounds) {
      for (int delta = -1; delta <= 1; ++delta) {
        for (uint16_t sign : {uint16_t{0u}, uint16_t{0x8000u}}) {
          const uint16_t bits = static_cast<uint16_t>(sign | static_cast<uint16_t>(b + delta));
          const __nv_fp6_storage_t out = __nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw{bits}, __NV_E2M3, mode);
          std::printf("bf16 %s %04x %02x\n", mname, unsigned(bits), unsigned(out));
        }
      }
    }
  }

  // Exhaustive widening over all 64 valid 6-bit E2M3 codes.
  for (unsigned code = 0; code < 64u; ++code) {
    const __nv_fp6_storage_t raw = static_cast<__nv_fp6_storage_t>(code);
    const __half_raw h = __nv_cvt_fp6_to_halfraw(raw, __NV_E2M3);
    const __nv_bfloat16_raw b = __nv_cvt_fp6_to_bf16raw(raw, __NV_E2M3);
    std::printf("widen %02x %04x %04x\n", code, unsigned(h.x), unsigned(b.x));
  }
  return 0;
}
