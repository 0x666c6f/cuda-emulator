// SPDX-License-Identifier: Apache-2.0
// Translation unit 2 (reverse include order: FP8 -> FP6 -> FP4):
// receives all 11 merged packed FP4/FP6/FP8 types across the TU boundary,
// emits their raw storage bits, and widens them back to float2/float4.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

__nv_fp4x4_e2m1 pack_fp4x4(float4 v);
__nv_fp6x2_e2m3 pack_fp6x2_e2m3(float2 v);
__nv_fp6x4_e3m2 pack_fp6x4_e3m2(float4 v);
__nv_fp6x4_e2m3 pack_fp6x4_e2m3(float4 v);
__nv_fp8x2_e4m3 pack_fp8x2_e4m3(float2 v);
__nv_fp8x2_e8m0 pack_fp8x2_e8m0(float2 v);
__nv_fp8x2_ue5m3 pack_fp8x2_ue5m3(float2 v);
__nv_fp8x4_e4m3 pack_fp8x4_e4m3(float4 v);
__nv_fp8x4_e8m0 pack_fp8x4_e8m0(float4 v);
__nv_fp8x4_e5m2 pack_fp8x4_e5m2(float4 v);
__nv_fp8x4_ue5m3 pack_fp8x4_ue5m3(float4 v);

static uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

static void emit2(const char* tag, unsigned raw, float2 w) {
  std::printf("%s %04x %08x %08x\n", tag, raw, f32_bits(w.x), f32_bits(w.y));
}

static void emit4(const char* tag, unsigned raw, float4 w) {
  std::printf("%s %08x %08x %08x %08x %08x\n", tag, raw,
              f32_bits(w.x), f32_bits(w.y), f32_bits(w.z), f32_bits(w.w));
}

int main() {
  const float2 pairs[] = {
      {-7.5f, 1.375f},
      {-0.0f, 0.0f},
      {1.25f, 448.0f},
      {114688.0f, 0.0625f},
  };
  for (const float2& p : pairs) {
    const __nv_fp6x2_e2m3 a = pack_fp6x2_e2m3(p);
    const __nv_fp8x2_e4m3 b = pack_fp8x2_e4m3(p);
    const __nv_fp8x2_e8m0 c = pack_fp8x2_e8m0(p);
    const __nv_fp8x2_ue5m3 d = pack_fp8x2_ue5m3(p);
    emit2("fp6x2_e2m3", unsigned(a.__x), static_cast<float2>(a));
    emit2("fp8x2_e4m3", unsigned(b.__x), static_cast<float2>(b));
    emit2("fp8x2_e8m0", unsigned(c.__x), static_cast<float2>(c));
    emit2("fp8x2_ue5m3", unsigned(d.__x), static_cast<float2>(d));
  }

  const float4 quads[] = {
      {-6.0f, -0.0f, 1.5f, 6.0f},
      {-28.0f, 0.25f, -1.75f, 7.5f},
      {-448.0f, 1.25f, 57344.0f, 114688.0f},
      {0.0f, -1e9f, 1e9f, 3.5f},
  };
  for (const float4& q : quads) {
    const __nv_fp4x4_e2m1 f4 = pack_fp4x4(q);
    const __nv_fp6x4_e3m2 f6a = pack_fp6x4_e3m2(q);
    const __nv_fp6x4_e2m3 f6b = pack_fp6x4_e2m3(q);
    const __nv_fp8x4_e4m3 f8a = pack_fp8x4_e4m3(q);
    const __nv_fp8x4_e8m0 f8b = pack_fp8x4_e8m0(q);
    const __nv_fp8x4_e5m2 f8c = pack_fp8x4_e5m2(q);
    const __nv_fp8x4_ue5m3 f8d = pack_fp8x4_ue5m3(q);
    emit4("fp4x4_e2m1", unsigned(f4.__x), static_cast<float4>(f4));
    emit4("fp6x4_e3m2", f6a.__x, static_cast<float4>(f6a));
    emit4("fp6x4_e2m3", f6b.__x, static_cast<float4>(f6b));
    emit4("fp8x4_e4m3", f8a.__x, static_cast<float4>(f8a));
    emit4("fp8x4_e8m0", f8b.__x, static_cast<float4>(f8b));
    emit4("fp8x4_e5m2", f8c.__x, static_cast<float4>(f8c));
    emit4("fp8x4_ue5m3", f8d.__x, static_cast<float4>(f8d));
  }
  return 0;
}
