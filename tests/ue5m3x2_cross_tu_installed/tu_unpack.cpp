// SPDX-License-Identifier: Apache-2.0
// Consumer TU: includes cuda_fp4.h -> cuda_fp6.h -> cuda_fp8.h and unpacks UE5M3x2 values from tu_pack.cpp.
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>

__nv_fp8x2_storage_t pack_f32_ue5m3x2(uint32_t lo_bits, uint32_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode);
__nv_fp8x2_storage_t pack_f64_ue5m3x2(uint64_t lo_bits, uint64_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode);
__nv_fp8x2_storage_t pack_f16_ue5m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode);
__nv_fp8x2_storage_t pack_bf16_ue5m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode);
void fill_special_ue5m3x2(__nv_fp8x2_storage_t* out, int count);

namespace {

struct Pair32 { uint32_t x, y; };
struct Pair64 { uint64_t x, y; };
struct Pair16 { uint16_t x, y; };

constexpr __nv_saturation_t kSats[2] = {__NV_NOSAT, __NV_SATFINITE};
constexpr const char* kSatNames[2] = {"nosat", "sat"};
constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

constexpr Pair32 kF32Pairs[] = {
    {0x37000000u, 0x37800000u},  // (2^-17 min subnormal, 2^-16)
    {0xBF880000u, 0x3FC80000u},  // (-1.0625 halfway, +1.5625 halfway)
    {0x47700000u, 0x47780000u},  // (61440.0 max finite, 63488.0 overflow boundary)
    {0x7F800000u, 0xBF800000u},  // (+Inf, -1.0)
    {0xFFC00000u, 0x00000000u},  // (-qNaN, +0.0)
};

constexpr Pair64 kF64Pairs[] = {
    {0x3EE0000000000000ull, 0x3EF0000000000000ull},
    {0xBFF1000000000000ull, 0x3FF9000000000000ull},
    {0x40EE000000000000ull, 0x40EF000000000000ull},
    {0x7FF0000000000000ull, 0xBFF0000000000000ull},
    {0xFFF8000000000000ull, 0x0000000000000000ull},
};

constexpr Pair16 kF16Pairs[] = {
    {0x0080u, 0x0100u},  // (2^-17, 2^-16)
    {0xBC40u, 0x3E40u},  // (-1.0625, +1.5625)
    {0x7B80u, 0x7BC0u},  // (61440.0, 63488.0)
    {0x7C00u, 0xBC00u},  // (+Inf, -1.0)
    {0xFE00u, 0x0000u},  // (-qNaN, +0.0)
};

constexpr Pair16 kBf16Pairs[] = {
    {0x3700u, 0x3780u},  // (2^-17, 2^-16)
    {0xBF88u, 0x3FC8u},  // (-1.0625, +1.5625)
    {0x4770u, 0x4778u},  // (61440.0, 63488.0)
    {0x7F80u, 0xBF80u},  // (+Inf, -1.0)
    {0xFFC0u, 0x0000u},  // (-qNaN, +0.0)
};

void emit(const char* tag, const char* sname, const char* mname, __nv_fp8x2_storage_t raw) {
  const __half2_raw h = __nv_cvt_ue5m3x2_to_halfraw2(raw);
  const __nv_bfloat162_raw b = __nv_cvt_ue5m3x2_to_bf162raw(raw);
  std::printf("%s %s %s %04x %04x %04x %04x %04x\n",
              tag, sname, mname, unsigned(raw), unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
}

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];
    for (int mi = 0; mi < 4; ++mi) {
      const auto mode = kModes[mi];
      const char* mname = kModeNames[mi];
      for (const auto p : kF32Pairs) emit("f32x2", sname, mname, pack_f32_ue5m3x2(p.x, p.y, sat, mode));
      for (const auto p : kF64Pairs) emit("f64x2", sname, mname, pack_f64_ue5m3x2(p.x, p.y, sat, mode));
      for (const auto p : kF16Pairs) emit("f16x2", sname, mname, pack_f16_ue5m3x2(p.x, p.y, sat, mode));
      for (const auto p : kBf16Pairs) emit("bf16x2", sname, mname, pack_bf16_ue5m3x2(p.x, p.y, sat, mode));
    }
  }

  __nv_fp8x2_storage_t special[8];
  fill_special_ue5m3x2(special, 8);
  for (int i = 0; i < 8; ++i) emit("sp", "raw", "none", special[i]);
  return 0;
}
