// SPDX-License-Identifier: Apache-2.0
// Producer TU: includes cuda_fp8.h first and packs asymmetric E4M3x2 values across a TU boundary.
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>

#include <cstdint>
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

}  // namespace

__nv_fp8x2_storage_t pack_f32_e4m3x2(uint32_t lo_bits, uint32_t hi_bits, __nv_saturation_t sat) {
  return __nv_cvt_float2_to_fp8x2(float2{f32_from_bits(lo_bits), f32_from_bits(hi_bits)}, sat, __NV_E4M3);
}

__nv_fp8x2_storage_t pack_f64_e4m3x2(uint64_t lo_bits, uint64_t hi_bits, __nv_saturation_t sat) {
  return __nv_cvt_double2_to_fp8x2(double2{f64_from_bits(lo_bits), f64_from_bits(hi_bits)}, sat, __NV_E4M3);
}

__nv_fp8x2_storage_t pack_f16_e4m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat) {
  return __nv_cvt_halfraw2_to_fp8x2(__half2_raw{lo_bits, hi_bits}, sat, __NV_E4M3);
}

__nv_fp8x2_storage_t pack_bf16_e4m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat) {
  return __nv_cvt_bfloat16raw2_to_fp8x2(__nv_bfloat162_raw{lo_bits, hi_bits}, sat, __NV_E4M3);
}

void fill_special_e4m3x2(__nv_fp8x2_storage_t* out, int count) {
  static constexpr __nv_fp8x2_storage_t kWords[8] = {
      0x8000u, 0x0080u, 0xFE7Eu, 0x7EFEu, 0xFF7Fu, 0x7FFFu, 0x0807u, 0x0708u,
  };
  for (int i = 0; i < count && i < 8; ++i) out[i] = kWords[i];
}
