// SPDX-License-Identifier: Apache-2.0
// Producer TU: includes cuda_fp8.h first and packs asymmetric UE5M3x2 values across a TU boundary.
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

__nv_fp8x2_storage_t pack_f32_ue5m3x2(uint32_t lo_bits, uint32_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_float2_to_ue5m3x2(float2{f32_from_bits(lo_bits), f32_from_bits(hi_bits)}, sat, mode);
}

__nv_fp8x2_storage_t pack_f64_ue5m3x2(uint64_t lo_bits, uint64_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_double2_to_ue5m3x2(double2{f64_from_bits(lo_bits), f64_from_bits(hi_bits)}, sat, mode);
}

__nv_fp8x2_storage_t pack_f16_ue5m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_half2raw_to_ue5m3x2(__half2_raw{lo_bits, hi_bits}, sat, mode);
}

__nv_fp8x2_storage_t pack_bf16_ue5m3x2(uint16_t lo_bits, uint16_t hi_bits, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_bfloat162raw_to_ue5m3x2(__nv_bfloat162_raw{lo_bits, hi_bits}, sat, mode);
}

void fill_special_ue5m3x2(__nv_fp8x2_storage_t* out, int count) {
  static constexpr __nv_fp8x2_storage_t kWords[8] = {
      0x0100u, 0x0001u, 0xF700u, 0x00F7u, 0xF8F7u, 0xF7F8u, 0xFFF8u, 0xF8FFu,
  };
  for (int i = 0; i < count && i < 8; ++i) out[i] = kWords[i];
}
