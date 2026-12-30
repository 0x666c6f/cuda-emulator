// SPDX-License-Identifier: Apache-2.0
// Verify array stride, alignment, struct-member offset, and byte-copy
// preservation for all 11 merged packed FP4, FP6, and FP8 classes.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

template <class T> struct Padded {
  uint8_t tag;
  T value;
};

template <class T, std::size_t ExpectedSize, std::size_t ExpectedAlign>
constexpr bool check_array_abi() {
  return sizeof(T) == ExpectedSize &&
         alignof(T) == ExpectedAlign &&
         sizeof(T[4]) == 4 * ExpectedSize &&
         sizeof(std::array<T, 4>) == 4 * ExpectedSize &&
         offsetof(Padded<T>, value) == ExpectedAlign &&
         std::is_standard_layout_v<T> &&
         std::is_trivially_copyable_v<T>;
}

static_assert(check_array_abi<__nv_fp4x4_e2m1, 2, 2>());
static_assert(check_array_abi<__nv_fp6x2_e2m3, 2, 2>());
static_assert(check_array_abi<__nv_fp6x4_e3m2, 4, 4>());
static_assert(check_array_abi<__nv_fp6x4_e2m3, 4, 4>());
static_assert(check_array_abi<__nv_fp8x2_e4m3, 2, 2>());
static_assert(check_array_abi<__nv_fp8x2_e8m0, 2, 2>());
static_assert(check_array_abi<__nv_fp8x2_ue5m3, 2, 2>());
static_assert(check_array_abi<__nv_fp8x4_e4m3, 4, 4>());
static_assert(check_array_abi<__nv_fp8x4_e8m0, 4, 4>());
static_assert(check_array_abi<__nv_fp8x4_e5m2, 4, 4>());
static_assert(check_array_abi<__nv_fp8x4_ue5m3, 4, 4>());

static uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

template <class T>
static void check_pair_array(const char* name, const float2 (&in)[4]) {
  T src[4];
  for (int i = 0; i < 4; ++i) src[i] = T(in[i]);
  const std::uintptr_t stride = reinterpret_cast<std::uintptr_t>(&src[1]) - reinterpret_cast<std::uintptr_t>(&src[0]);
  if (stride != sizeof(T)) std::abort();

  unsigned char bytes[4 * sizeof(T)];
  std::memcpy(bytes, src, sizeof(bytes));
  T dst[4];
  std::memcpy(dst, bytes, sizeof(bytes));
  if (std::memcmp(src, dst, sizeof(bytes)) != 0) std::abort();

  std::printf("%s stride=%zu align=%zu off=%zu", name, sizeof(T), alignof(T), offsetof(Padded<T>, value));
  for (std::size_t i = 0; i < sizeof(bytes); ++i) std::printf(" %02x", unsigned(bytes[i]));
  for (int i = 0; i < 4; ++i) {
    const float2 w = static_cast<float2>(dst[i]);
    std::printf(" |%08x,%08x", f32_bits(w.x), f32_bits(w.y));
  }
  std::printf("\n");
}

template <class T>
static void check_quad_array(const char* name, const float4 (&in)[4]) {
  T src[4];
  for (int i = 0; i < 4; ++i) src[i] = T(in[i]);
  const std::uintptr_t stride = reinterpret_cast<std::uintptr_t>(&src[1]) - reinterpret_cast<std::uintptr_t>(&src[0]);
  if (stride != sizeof(T)) std::abort();

  unsigned char bytes[4 * sizeof(T)];
  std::memcpy(bytes, src, sizeof(bytes));
  T dst[4];
  std::memcpy(dst, bytes, sizeof(bytes));
  if (std::memcmp(src, dst, sizeof(bytes)) != 0) std::abort();

  std::printf("%s stride=%zu align=%zu off=%zu", name, sizeof(T), alignof(T), offsetof(Padded<T>, value));
  for (std::size_t i = 0; i < sizeof(bytes); ++i) std::printf(" %02x", unsigned(bytes[i]));
  for (int i = 0; i < 4; ++i) {
    const float4 w = static_cast<float4>(dst[i]);
    std::printf(" |%08x,%08x,%08x,%08x", f32_bits(w.x), f32_bits(w.y), f32_bits(w.z), f32_bits(w.w));
  }
  std::printf("\n");
}

int main() {
  const float2 pairs[4] = {
      {-7.5f, 1.375f},
      {-0.0f, 0.0f},
      {1.25f, 448.0f},
      {114688.0f, 0.0625f},
  };
  const float4 quads[4] = {
      {-6.0f, -0.0f, 1.5f, 6.0f},
      {-28.0f, 0.25f, -1.75f, 7.5f},
      {-448.0f, 1.25f, 57344.0f, 114688.0f},
      {0.0f, -1e9f, 1e9f, 3.5f},
  };

  check_quad_array<__nv_fp4x4_e2m1>("fp4x4_e2m1", quads);
  check_pair_array<__nv_fp6x2_e2m3>("fp6x2_e2m3", pairs);
  check_quad_array<__nv_fp6x4_e3m2>("fp6x4_e3m2", quads);
  check_quad_array<__nv_fp6x4_e2m3>("fp6x4_e2m3", quads);
  check_pair_array<__nv_fp8x2_e4m3>("fp8x2_e4m3", pairs);
  check_pair_array<__nv_fp8x2_e8m0>("fp8x2_e8m0", pairs);
  check_pair_array<__nv_fp8x2_ue5m3>("fp8x2_ue5m3", pairs);
  check_quad_array<__nv_fp8x4_e4m3>("fp8x4_e4m3", quads);
  check_quad_array<__nv_fp8x4_e8m0>("fp8x4_e8m0", quads);
  check_quad_array<__nv_fp8x4_e5m2>("fp8x4_e5m2", quads);
  check_quad_array<__nv_fp8x4_ue5m3>("fp8x4_ue5m3", quads);
  return 0;
}
