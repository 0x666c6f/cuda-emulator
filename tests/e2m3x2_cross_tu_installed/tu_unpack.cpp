// SPDX-License-Identifier: Apache-2.0
// Consumer TU: includes cuda_fp8.h -> cuda_fp4.h -> cuda_fp6.h and unpacks E2M3x2 values from tu_pack.cpp.
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp6.h>

#include <cstdint>
#include <cstdio>

__nv_fp6x2_storage_t pack_f32_e2m3x2(uint32_t lo_bits, uint32_t hi_bits, cudaRoundMode mode);
__nv_fp6x2_storage_t pack_f64_e2m3x2(uint64_t lo_bits, uint64_t hi_bits, cudaRoundMode mode);
__nv_fp6x2_storage_t pack_f16_e2m3x2(uint16_t lo_bits, uint16_t hi_bits, cudaRoundMode mode);
__nv_fp6x2_storage_t pack_bf16_e2m3x2(uint16_t lo_bits, uint16_t hi_bits, cudaRoundMode mode);
void fill_special_e2m3x2(__nv_fp6x2_storage_t* out, int count);

namespace {

struct Pair32 { uint32_t x, y; };
struct Pair64 { uint64_t x, y; };
struct Pair16 { uint16_t x, y; };

constexpr cudaRoundMode kModes[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
constexpr const char* kModeNames[4] = {"rn", "rz", "ru", "rd"};

constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x80000000u},  // (+0.0, -0.0)
    {0x80000000u, 0x00000000u},  // (-0.0, +0.0)
    {0x3D800001u, 0xBD800000u},  // (0.0625+ulp, -0.0625)
    {0x40E80001u, 0xC0E80000u},  // (7.25+ulp, -7.25)
    {0x40EFFFFFu, 0x40F00001u},  // (7.5-ulp, 7.5+ulp)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFFC00000u, 0x80000000u},  // (-qNaN, -0.0)
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x8000000000000000ull},
    {0x3FB0000000000001ull, 0xBFB0000000000000ull},
    {0x401D000000000001ull, 0xC01D000000000000ull},
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},
    {0xFFF8000000000000ull, 0x8000000000000000ull},
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x8000u},
    {0x2C01u, 0xAC00u},
    {0x4741u, 0xC740u},
    {0x7C00u, 0xFC00u},
    {0xFE00u, 0x8000u},
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x8000u},
    {0x3D81u, 0xBD80u},
    {0x40E9u, 0xC0E8u},
    {0x7F80u, 0xFF80u},
    {0xFFC0u, 0x8000u},
};

void emit(const char* tag, const char* mname, __nv_fp6x2_storage_t raw) {
  const __half2_raw h = __nv_cvt_fp6x2_to_halfraw2(raw, __NV_E2M3);
  const __nv_bfloat162_raw b = __nv_cvt_fp6x2_to_bf162raw(raw, __NV_E2M3);
  std::printf("%s %s %04x %04x %04x %04x %04x\n", tag, mname, unsigned(raw),
              unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
}

}  // namespace

int main() {
  for (int mi = 0; mi < 4; ++mi) {
    const auto mode = kModes[mi];
    const char* mname = kModeNames[mi];
    for (const auto p : kF32Pairs) emit("f32x2", mname, pack_f32_e2m3x2(p.x, p.y, mode));
    for (const auto p : kF64Pairs) emit("f64x2", mname, pack_f64_e2m3x2(p.x, p.y, mode));
    for (const auto p : kF16Pairs) emit("f16x2", mname, pack_f16_e2m3x2(p.x, p.y, mode));
    for (const auto p : kBf16Pairs) emit("bf16x2", mname, pack_bf16_e2m3x2(p.x, p.y, mode));
  }

  __nv_fp6x2_storage_t special[8];
  fill_special_e2m3x2(special, 8);
  for (int i = 0; i < 8; ++i) emit("sp", "raw", special[i]);
  return 0;
}
