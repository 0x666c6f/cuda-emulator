// SPDX-License-Identifier: Apache-2.0
// Consumer TU: includes cuda_fp4.h -> cuda_fp6.h -> cuda_fp8.h and unpacks E5M2x2 values from tu_pack.cpp.
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>

__nv_fp8x2_storage_t pack_f32_e5m2x2(uint32_t lo_bits, uint32_t hi_bits, __nv_saturation_t sat);
__nv_fp8x2_storage_t pack_f64_e5m2x2(uint64_t lo_bits, uint64_t hi_bits, __nv_saturation_t sat);
__nv_fp8x2_storage_t pack_f16_e5m2x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat);
__nv_fp8x2_storage_t pack_bf16_e5m2x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat);
void fill_special_e5m2x2(__nv_fp8x2_storage_t* out, int count);

namespace {

struct Pair32 { uint32_t x, y; };
struct Pair64 { uint64_t x, y; };
struct Pair16 { uint16_t x, y; };

constexpr __nv_saturation_t kSats[2] = {__NV_NOSAT, __NV_SATFINITE};
constexpr const char* kSatNames[2] = {"nosat", "sat"};

constexpr Pair32 kF32Pairs[] = {
    {0x00000000u, 0x80000000u},  // (+0.0, -0.0)
    {0x80000000u, 0x00000000u},  // (-0.0, +0.0)
    {0x37000000u, 0x37000001u},  // (2^-17, 2^-17+ulp)
    {0x476FFFFFu, 0x47700000u},  // (61440.0-ulp, 61440.0 cliff)
    {0xC76FFFFFu, 0xC7700000u},  // (-61440.0+ulp, -61440.0 cliff)
    {0x7F800000u, 0xFF800000u},  // (+Inf, -Inf)
    {0xFFC00000u, 0x80000000u},  // (-qNaN, -0.0)
};

constexpr Pair64 kF64Pairs[] = {
    {0x0000000000000000ull, 0x8000000000000000ull},
    {0x40EDFFFFFFFFFFFFull, 0x40EE000000000000ull},
    {0xC0EDFFFFFFFFFFFFull, 0xC0EE000000000000ull},
    {0x7FF0000000000000ull, 0xFFF0000000000000ull},
    {0x7FF8000000000000ull, 0xFFFC000000000000ull},
};

constexpr Pair16 kF16Pairs[] = {
    {0x0000u, 0x8000u},
    {0x7B7Fu, 0x7B80u},
    {0xFB7Fu, 0xFB80u},
    {0x7C00u, 0xFC00u},
    {0xFE00u, 0x8000u},
};

constexpr Pair16 kBf16Pairs[] = {
    {0x0000u, 0x8000u},
    {0x476Fu, 0x4770u},
    {0xC76Fu, 0xC770u},
    {0x7F80u, 0xFF80u},
    {0xFFC0u, 0x8000u},
};

void emit(const char* tag, const char* sname, __nv_fp8x2_storage_t raw) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E5M2);
  const __nv_bfloat162_raw b = __nv_cvt_fp8x2_to_bf162raw(raw, __NV_E5M2);
  std::printf("%s %s %04x %04x %04x %04x %04x\n", tag, sname, unsigned(raw),
              unsigned(h.x), unsigned(h.y), unsigned(b.x), unsigned(b.y));
}

}  // namespace

int main() {
  for (int si = 0; si < 2; ++si) {
    const auto sat = kSats[si];
    const char* sname = kSatNames[si];
    for (const auto p : kF32Pairs) emit("f32x2", sname, pack_f32_e5m2x2(p.x, p.y, sat));
    for (const auto p : kF64Pairs) emit("f64x2", sname, pack_f64_e5m2x2(p.x, p.y, sat));
    for (const auto p : kF16Pairs) emit("f16x2", sname, pack_f16_e5m2x2(p.x, p.y, sat));
    for (const auto p : kBf16Pairs) emit("bf16x2", sname, pack_bf16_e5m2x2(p.x, p.y, sat));
  }

  __nv_fp8x2_storage_t special[8];
  fill_special_e5m2x2(special, 8);
  for (int i = 0; i < 8; ++i) emit("sp", "raw", special[i]);
  return 0;
}
