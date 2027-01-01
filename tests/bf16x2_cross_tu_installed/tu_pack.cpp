// SPDX-License-Identifier: Apache-2.0
// Producer TU: includes cuda_bf16.h before cuda_fp16.h and packs asymmetric BF16x2 values across a TU boundary.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>

namespace {

float f32_from_bits(uint32_t b) {
  float v;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

}  // namespace

__nv_bfloat162 pack_halves_bf16x2(uint16_t lo_bits, uint16_t hi_bits) {
  return __halves2bfloat162(__ushort_as_bfloat16(lo_bits), __ushort_as_bfloat16(hi_bits));
}

__nv_bfloat162 pack_floats_bf16x2(uint32_t lo_f32, uint32_t hi_f32) {
  return __floats2bfloat162_rn(f32_from_bits(lo_f32), f32_from_bits(hi_f32));
}

__nv_bfloat162 pack_float2_bf16x2(uint32_t lo_f32, uint32_t hi_f32) {
  return __float22bfloat162_rn(float2{f32_from_bits(lo_f32), f32_from_bits(hi_f32)});
}

void combine_lanes_bf16x2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162* out_lows, __nv_bfloat162* out_highs) {
  *out_lows = __lows2bfloat162(a, b);
  *out_highs = __highs2bfloat162(a, b);
}

void fill_pairs_bf16x2(__nv_bfloat162* out_pair, int count) {
  static constexpr uint16_t kLanes[8][2] = {
      {0x0000u, 0x8000u},  // (+0.0, -0.0)
      {0x8000u, 0x0000u},  // (-0.0, +0.0)
      {0x0001u, 0x8001u},  // (+min_subnormal, -min_subnormal)
      {0x0080u, 0x8080u},  // (+min_normal, -min_normal)
      {0x3F80u, 0xC000u},  // (+1.0, -2.0)
      {0x7F7Fu, 0xFF7Fu},  // (+max_finite, -max_finite)
      {0x7F80u, 0xFF80u},  // (+Inf, -Inf)
      {0x7FC1u, 0xFF81u},  // (+qNaN payload, -sNaN payload)
  };
  for (int i = 0; i < count && i < 8; ++i) {
    out_pair[i] = __halves2bfloat162(__ushort_as_bfloat16(kLanes[i][0]), __ushort_as_bfloat16(kLanes[i][1]));
  }
}
