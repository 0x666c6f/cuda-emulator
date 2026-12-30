// SPDX-License-Identifier: Apache-2.0
// Translation unit 2 (reverse include order: FP8 -> FP6 -> FP4):
// transports all 5 merged scalar small-float classes by value across the TU boundary
// and verifies exact raw storage bits and widened conversions.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

__nv_fp4_e2m1 make_fp4(float x);
__nv_fp4_e2m1 echo_fp4(__nv_fp4_e2m1 v);

__nv_fp6_e3m2 make_fp6(float x);
__nv_fp6_e3m2 echo_fp6(__nv_fp6_e3m2 v);

__nv_fp8_e4m3 make_fp8_e4m3(float x);
__nv_fp8_e4m3 echo_fp8_e4m3(__nv_fp8_e4m3 v);

__nv_fp8_e8m0 make_fp8_e8m0(float x);
__nv_fp8_e8m0 echo_fp8_e8m0(__nv_fp8_e8m0 v);

__nv_fp8_ue5m3 make_fp8_ue5m3(float x);
__nv_fp8_ue5m3 echo_fp8_ue5m3(__nv_fp8_ue5m3 v);

static uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

template <class T>
static void emit_scalar(const char* tag, T v) {
  std::printf("%s %02x %08x %d %d\n", tag, unsigned(v.__x),
              f32_bits(static_cast<float>(v)), int(static_cast<bool>(v)),
              static_cast<int>(v));
}

int main() {
  const float samples[] = {
      0.0f, -0.0f, 0.25f, 0.5f, -1.375f, 1.75f, -6.0f, 6.0f,
      -28.0f, 28.0f, -448.0f, 448.0f, 114688.0f, 1e9f, -1e9f,
  };
  for (float x : samples) {
    emit_scalar("fp4_e2m1", echo_fp4(make_fp4(x)));
    emit_scalar("fp6_e3m2", echo_fp6(make_fp6(x)));
    emit_scalar("fp8_e4m3", echo_fp8_e4m3(make_fp8_e4m3(x)));
    emit_scalar("fp8_e8m0", echo_fp8_e8m0(make_fp8_e8m0(x)));
    emit_scalar("fp8_ue5m3", echo_fp8_ue5m3(make_fp8_ue5m3(x)));
  }
  return 0;
}
