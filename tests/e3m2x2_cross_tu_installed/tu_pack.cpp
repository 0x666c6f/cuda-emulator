// SPDX-License-Identifier: Apache-2.0
// Producer TU: includes cuda_fp6.h first and packs asymmetric E3M2x2 values across a TU boundary.
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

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

__nv_fp6x2_storage_t pack_f32_e3m2x2(uint32_t lo_bits, uint32_t hi_bits, cudaRoundMode mode) {
  return __nv_cvt_float2_to_fp6x2(float2{f32_from_bits(lo_bits), f32_from_bits(hi_bits)}, __NV_E3M2, mode);
}

__nv_fp6x2_storage_t pack_f64_e3m2x2(uint64_t lo_bits, uint64_t hi_bits, cudaRoundMode mode) {
  return __nv_cvt_double2_to_fp6x2(double2{f64_from_bits(lo_bits), f64_from_bits(hi_bits)}, __NV_E3M2, mode);
}

__nv_fp6x2_storage_t pack_f16_e3m2x2(uint16_t lo_bits, uint16_t hi_bits, cudaRoundMode mode) {
  return __nv_cvt_halfraw2_to_fp6x2(__half2_raw{lo_bits, hi_bits}, __NV_E3M2, mode);
}

__nv_fp6x2_storage_t pack_bf16_e3m2x2(uint16_t lo_bits, uint16_t hi_bits, cudaRoundMode mode) {
  return __nv_cvt_bfloat16raw2_to_fp6x2(__nv_bfloat162_raw{lo_bits, hi_bits}, __NV_E3M2, mode);
}

void fill_special_e3m2x2(__nv_fp6x2_storage_t* out, int count) {
  static constexpr __nv_fp6x2_storage_t kWords[8] = {
      0x2000u, 0x0020u, 0x3F1Fu, 0x1F3Fu, 0x2101u, 0x0121u, 0x3E1Eu, 0x1E3Eu,
  };
  for (int i = 0; i < count && i < 8; ++i) out[i] = kWords[i];
}
