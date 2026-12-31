// SPDX-License-Identifier: Apache-2.0
// Producer TU: includes cuda_fp16.h before cuda_runtime.h and packs asymmetric FP16x2 (__half2) values across a TU boundary.
#include <cuda_fp16.h>
#if __has_include(<half.h>)
#include <half.h>
#endif
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace {

float f32_from_bits(uint32_t b) {
  float v;
  std::memcpy(&v, &b, sizeof(v));
  return v;
}

}  // namespace

__half2 pack_halves_fp16x2(uint16_t lo_bits, uint16_t hi_bits) {
  return __halves2half2(__ushort_as_half(lo_bits), __ushort_as_half(hi_bits));
}

__half2 pack_floats_fp16x2(uint32_t lo_f32, uint32_t hi_f32) {
  return __floats2half2_rn(f32_from_bits(lo_f32), f32_from_bits(hi_f32));
}

__half2 pack_float2_fp16x2(uint32_t lo_f32, uint32_t hi_f32) {
  return __float22half2_rn(float2{f32_from_bits(lo_f32), f32_from_bits(hi_f32)});
}

void combine_lanes_fp16x2(__half2 a, __half2 b, __half2* out_lows, __half2* out_highs) {
  *out_lows = __lows2half2(a, b);
  *out_highs = __highs2half2(a, b);
}

void fill_pairs_fp16x2(__half2* out_pair, int count) {
  static constexpr uint16_t kLanes[8][2] = {
      {0x0000u, 0x8000u},  // (+0.0, -0.0)
      {0x8000u, 0x0000u},  // (-0.0, +0.0)
      {0x0001u, 0x8001u},  // (+min_subnormal, -min_subnormal)
      {0x0400u, 0x8400u},  // (+min_normal, -min_normal)
      {0x3C00u, 0xC000u},  // (+1.0, -2.0)
      {0x7BFFu, 0xFBFFu},  // (+max_finite, -max_finite)
      {0x7C00u, 0xFC00u},  // (+Inf, -Inf)
      {0x7E01u, 0xFE05u},  // (+qNaN payload, -qNaN payload)
  };
  for (int i = 0; i < count && i < 8; ++i) {
    out_pair[i] = __halves2half2(__ushort_as_half(kLanes[i][0]), __ushort_as_half(kLanes[i][1]));
  }
}
