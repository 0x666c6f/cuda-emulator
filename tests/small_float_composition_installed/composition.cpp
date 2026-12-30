// SPDX-License-Identifier: Apache-2.0
// Mixed FP4, FP6, and FP8 header include-order composition check for all 16
// merged small-float classes (233 declarations) on main.
#define __NV_NO_VECTOR_DEPRECATION_DIAG

#if ORDER_MODE == 0
#include <cuda_fp4.h>
#define CHECK_FP4 1
#elif ORDER_MODE == 1
#include <cuda_fp6.h>
#define CHECK_FP6 1
#elif ORDER_MODE == 2
#include <cuda_fp8.h>
#define CHECK_FP8 1
#elif ORDER_MODE == 3
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>
#define CHECK_FP4 1
#define CHECK_FP6 1
#define CHECK_FP8 1
#elif ORDER_MODE == 4
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#define CHECK_FP4 1
#define CHECK_FP6 1
#define CHECK_FP8 1
#else
#error "ORDER_MODE must be 0..4"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

template <class F, std::size_t Sz, std::size_t Al, class Storage>
constexpr bool check_layout() {
  return sizeof(F) == Sz && alignof(F) == Al &&
         std::is_same_v<decltype(F::__x), Storage> &&
         std::is_standard_layout_v<F> &&
         std::is_trivially_copyable_v<F> &&
         std::is_trivially_default_constructible_v<F>;
}

static uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

static void emit_f4(const char* tag, float4 v) {
  std::printf("%s %08x %08x %08x %08x\n", tag,
              f32_bits(v.x), f32_bits(v.y), f32_bits(v.z), f32_bits(v.w));
}

#if defined(CHECK_FP6) || defined(CHECK_FP8)
static void emit_f2(const char* tag, float2 v) {
  std::printf("%s %08x %08x\n", tag, f32_bits(v.x), f32_bits(v.y));
}
#endif

#ifdef CHECK_FP4
static_assert(check_layout<__nv_fp4_e2m1, 1, 1, __nv_fp4_storage_t>());
static_assert(check_layout<__nv_fp4x4_e2m1, 2, 2, __nv_fp4x4_storage_t>());
static_assert(std::is_same_v<__nv_fp4_storage_t, unsigned char>);
static_assert(std::is_same_v<__nv_fp4x4_storage_t, unsigned short>);

static void run_fp4() {
  const float samples[] = {0.0f, -0.0f, 0.5f, -1.5f, 3.25f, 6.0f, -6.0f, 99.0f, -99.0f};
  for (float x : samples) {
    __nv_fp4_e2m1 v(x);
    std::printf("fp4_s %02x %08x %d\n", unsigned(v.__x), f32_bits(static_cast<float>(v)), int(static_cast<bool>(v)));
  }
  const float4 q{-6.0f, -0.0f, 1.5f, 6.0f};
  __nv_fp4x4_e2m1 p(q);
  std::printf("fp4x4 %04x\n", unsigned(p.__x));
  emit_f4("fp4x4_w", static_cast<float4>(p));
}
#endif

#ifdef CHECK_FP6
static_assert(check_layout<__nv_fp6_e3m2, 1, 1, __nv_fp6_storage_t>());
static_assert(check_layout<__nv_fp6x2_e2m3, 2, 2, __nv_fp6x2_storage_t>());
static_assert(check_layout<__nv_fp6x4_e3m2, 4, 4, __nv_fp6x4_storage_t>());
static_assert(check_layout<__nv_fp6x4_e2m3, 4, 4, __nv_fp6x4_storage_t>());
static_assert(std::is_same_v<__nv_fp6_storage_t, unsigned char>);
static_assert(std::is_same_v<__nv_fp6x2_storage_t, unsigned short>);
static_assert(std::is_same_v<__nv_fp6x4_storage_t, unsigned int>);

static void run_fp6() {
  const float samples[] = {0.0f, -0.0f, 0.25f, -1.75f, 7.5f, -28.0f, 100.0f, -100.0f};
  for (float x : samples) {
    __nv_fp6_e3m2 v(x);
    std::printf("fp6_s %02x %08x %d\n", unsigned(v.__x), f32_bits(static_cast<float>(v)), int(static_cast<bool>(v)));
  }
  const float2 d{-7.5f, 1.375f};
  __nv_fp6x2_e2m3 p2(d);
  std::printf("fp6x2 %04x\n", unsigned(p2.__x));
  emit_f2("fp6x2_w", static_cast<float2>(p2));

  const float4 q{-28.0f, -0.0f, 1.75f, 7.5f};
  __nv_fp6x4_e3m2 q32(q);
  __nv_fp6x4_e2m3 q23(q);
  std::printf("fp6x4 %08x %08x\n", q32.__x, q23.__x);
  emit_f4("fp6x4_32_w", static_cast<float4>(q32));
  emit_f4("fp6x4_23_w", static_cast<float4>(q23));
}
#endif

#ifdef CHECK_FP8
static_assert(check_layout<__nv_fp8_e4m3, 1, 1, __nv_fp8_storage_t>());
static_assert(check_layout<__nv_fp8_e8m0, 1, 1, __nv_fp8_storage_t>());
static_assert(check_layout<__nv_fp8_ue5m3, 1, 1, __nv_fp8_storage_t>());
static_assert(check_layout<__nv_fp8x2_e4m3, 2, 2, __nv_fp8x2_storage_t>());
static_assert(check_layout<__nv_fp8x2_e8m0, 2, 2, __nv_fp8x2_storage_t>());
static_assert(check_layout<__nv_fp8x2_ue5m3, 2, 2, __nv_fp8x2_storage_t>());
static_assert(check_layout<__nv_fp8x4_e4m3, 4, 4, __nv_fp8x4_storage_t>());
static_assert(check_layout<__nv_fp8x4_e8m0, 4, 4, __nv_fp8x4_storage_t>());
static_assert(check_layout<__nv_fp8x4_e5m2, 4, 4, __nv_fp8x4_storage_t>());
static_assert(check_layout<__nv_fp8x4_ue5m3, 4, 4, __nv_fp8x4_storage_t>());
static_assert(std::is_same_v<__nv_fp8_storage_t, unsigned char>);
static_assert(std::is_same_v<__nv_fp8x2_storage_t, unsigned short>);
static_assert(std::is_same_v<__nv_fp8x4_storage_t, unsigned int>);

static void run_fp8() {
  const float samples[] = {0.0f, -0.0f, 1.0f, 1.5f, -448.0f, 448.0f, 114688.0f, 1e9f, -1e9f};
  for (float x : samples) {
    __nv_fp8_e4m3 a(x);
    __nv_fp8_e8m0 b(x);
    __nv_fp8_ue5m3 c(x);
    std::printf("fp8_s %02x:%08x:%d %02x:%08x:%d %02x:%08x:%d\n",
                unsigned(a.__x), f32_bits(static_cast<float>(a)), int(static_cast<bool>(a)),
                unsigned(b.__x), f32_bits(static_cast<float>(b)), int(static_cast<bool>(b)),
                unsigned(c.__x), f32_bits(static_cast<float>(c)), int(static_cast<bool>(c)));
  }
  const float2 d{1.25f, 448.0f};
  __nv_fp8x2_e4m3 p2a(d);
  __nv_fp8x2_e8m0 p2b(d);
  __nv_fp8x2_ue5m3 p2c(d);
  std::printf("fp8x2 %04x %04x %04x\n", unsigned(p2a.__x), unsigned(p2b.__x), unsigned(p2c.__x));
  emit_f2("fp8x2_a_w", static_cast<float2>(p2a));
  emit_f2("fp8x2_b_w", static_cast<float2>(p2b));
  emit_f2("fp8x2_c_w", static_cast<float2>(p2c));

  const float4 q{-448.0f, -0.0f, 1.5f, 57344.0f};
  __nv_fp8x4_e4m3 q4a(q);
  __nv_fp8x4_e8m0 q4b(q);
  __nv_fp8x4_e5m2 q4c(q);
  __nv_fp8x4_ue5m3 q4d(q);
  std::printf("fp8x4 %08x %08x %08x %08x\n", q4a.__x, q4b.__x, q4c.__x, q4d.__x);
  emit_f4("fp8x4_a_w", static_cast<float4>(q4a));
  emit_f4("fp8x4_b_w", static_cast<float4>(q4b));
  emit_f4("fp8x4_c_w", static_cast<float4>(q4c));
  emit_f4("fp8x4_d_w", static_cast<float4>(q4d));
}
#endif

int main() {
#ifdef CHECK_FP4
  run_fp4();
#endif
#ifdef CHECK_FP6
  run_fp6();
#endif
#ifdef CHECK_FP8
  run_fp8();
#endif
  return 0;
}
