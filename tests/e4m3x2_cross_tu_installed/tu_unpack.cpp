// SPDX-License-Identifier: Apache-2.0
// Consumer TU: includes cuda_fp4.h -> cuda_fp6.h -> cuda_fp8.h and unpacks E4M3x2 values from tu_pack.cpp.
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>

__nv_fp8x2_storage_t pack_f32_e4m3x2(uint32_t lo_bits, uint32_t hi_bits, __nv_saturation_t sat);
__nv_fp8x2_storage_t pack_f64_e4m3x2(uint64_t lo_bits, uint64_t hi_bits, __nv_saturation_t sat);
__nv_fp8x2_storage_t pack_f16_e4m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat);
__nv_fp8x2_storage_t pack_bf16_e4m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat);
void fill_special_e4m3x2(__nv_fp8x2_storage_t* out, int count);

namespace {

struct Pair32 { uint32_t x, y; };
struct Pair64 { uint64_t x, y; };
struct Pair16 { uint16_t x, y; };

constexpr __nv_saturation_t kSats[2] = {__NV_NOSAT, __NV_SATFINITE};
constexpr const char* kSatNames[2] = {"nosat", "sat"};

constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x80000000u},  // (+0.0, -0.0)
    {0x80000000u, 0x00000000u},  // (-0.0, +0.0)
    {0x3A800000u, 0x3A800001u},  // (2^-10, 2^-10+ulp)
    {0x43E80000u, 0x43E80001u},  // (464.0 tie, 464.0+ulp cliff)
    {0xC3E80000u, 0xC3E80001u},  // (-464.0 tie, -464.0-ulp cliff)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFFC00000u, 0x80000000u},  // (-qNaN, -0.0)
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x8000000000000000ull},
    {0x407D000000000000ull, 0x407D000000000001ull},
    {0xC07D000000000000ull, 0xC07D000000000001ull},
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},
    {0x7FF8000000000000ull, 0xFFF8000000000000ull},
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x8000u},
    {0x5F40u, 0x5F41u},
    {0xDF40u, 0xDF41u},
    {0x7C00u, 0xFC00u},
    {0xFE00u, 0x8000u},
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x8000u},
    {0x43E8u, 0x43E9u},
    {0xC3E8u, 0xC3E9u},
    {0x7F80u, 0xFF80u},
    {0xFFC0u, 0x8000u},
};

void emit(const char* tag, const char* sname, __nv_fp8x2_storage_t raw) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
  const __nv_bfloat162_raw b = __nv_cvt_fp8x2_to_bf162raw(raw, __NV_E4M3);
  std::printf("%s %s %04x %04x %04x %04x %04x\n", tag, sname, unsigned(raw),
              unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
}

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];
    for (const auto p : kF32Pairs) emit("f32x2", sname, pack_f32_e4m3x2(p.x, p.y, sat));
    for (const auto p : kF64Pairs) emit("f64x2", sname, pack_f64_e4m3x2(p.x, p.y, sat));
    for (const auto p : kF16Pairs) emit("f16x2", sname, pack_f16_e4m3x2(p.x, p.y, sat));
    for (const auto p : kBf16Pairs) emit("bf16x2", sname, pack_bf16_e4m3x2(p.x, p.y, sat));
  }

  __nv_fp8x2_storage_t special[8];
  fill_special_e4m3x2(special, 8);
  for (int i = 0; i < 8; ++i) emit("sp", "raw", special[i]);
  return 0;
}
