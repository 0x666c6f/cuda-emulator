// SPDX-License-Identifier: Apache-2.0
// Verifies __x / code storage aliasing, exact ABI (size, alignment, offset,
// standard-layout, trivially-copyable), and CCCL 13.5 derived-member access
// (using _Tp::__x) for half/__half and __nv_bfloat16 in both plain and class modes.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace {

// Matches CCCL 13.5 cuda/std/__floating_point/storage.h __cccl_nvfp_manip_helper.
template <class T>
struct manip_helper : T {
  using T::__x;
  constexpr manip_helper(const T& v) : T(v) {}
};

template <class T>
constexpr uint16_t get_storage(const T& v) {
  return manip_helper<T>{v}.__x;
}

template <class T>
struct storage_checks {
  static_assert(sizeof(T) == 2, "half/bf16 must be 2 bytes");
  static_assert(alignof(T) == 2, "half/bf16 must be 2-byte aligned");
  static_assert(std::is_trivially_copyable_v<T>, "half/bf16 must be trivially copyable");
  static_assert(std::is_standard_layout_v<T>, "half/bf16 must be standard layout");
  static_assert(offsetof(T, __x) == 0, "__x must be at offset 0");
  static_assert(offsetof(T, code) == 0, "code must be at offset 0");
  static_assert(sizeof(decltype(T::__x)) == 2, "__x must be 16-bit");
  static_assert(sizeof(decltype(T::code)) == 2, "code must be 16-bit");
};

template struct storage_checks<half>;
template struct storage_checks<__nv_bfloat16>;
static_assert(sizeof(__nv_bfloat162) == 4 && alignof(__nv_bfloat162) == 4);

#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
static_assert(std::is_same_v<half, __half>);
static_assert(sizeof(__half2) == 4 && alignof(__half2) == 4);
static_assert(sizeof(__half_raw) == 2 && alignof(__half_raw) == 2);
static_assert(sizeof(__nv_bfloat16_raw) == 2 && alignof(__nv_bfloat16_raw) == 2);
static_assert(offsetof(__half_raw, x) == 0);
static_assert(offsetof(__nv_bfloat16_raw, x) == 0);

constexpr __half kConstHalf(__half_raw{0x7C00u});
constexpr __nv_bfloat16 kConstBf16(__nv_bfloat16_raw{0x7FC0u});
static_assert(get_storage(kConstHalf) == 0x7C00u);
static_assert(get_storage(kConstBf16) == 0x7FC0u);
#endif

constexpr uint16_t kHalfPatterns[8] = {
    0x0000u, 0x8000u, 0x3C00u, 0xBC00u, 0x0001u, 0x7C00u, 0xFC00u, 0x7E00u,
};
constexpr uint16_t kBf16Patterns[8] = {
    0x0000u, 0x8000u, 0x3F80u, 0xBF80u, 0x0001u, 0x7F80u, 0xFF80u, 0x7FC0u,
};

template <class T>
bool check_aliasing(const uint16_t (&patterns)[8], const char* label) {
  for (uint16_t w : patterns) {
    T a{};
    a.__x = w;
    uint16_t raw_a = 0;
    std::memcpy(&raw_a, &a, sizeof(raw_a));
    if (a.code != w || raw_a != w || get_storage(a) != w) {
      std::fprintf(stderr, "FAIL %s write __x=0x%04x: code=0x%04x raw=0x%04x\n",
                   label, w, static_cast<unsigned>(a.code), static_cast<unsigned>(raw_a));
      return false;
    }

    T b{};
    b.code = w;
    uint16_t raw_b = 0;
    std::memcpy(&raw_b, &b, sizeof(raw_b));
    if (b.__x != w || raw_b != w || get_storage(b) != w) {
      std::fprintf(stderr, "FAIL %s write code=0x%04x: __x=0x%04x raw=0x%04x\n",
                   label, w, static_cast<unsigned>(b.__x), static_cast<unsigned>(raw_b));
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!check_aliasing<half>(kHalfPatterns, "half")) return 1;
  if (!check_aliasing<__nv_bfloat16>(kBf16Patterns, "__nv_bfloat16")) return 2;

  for (uint16_t w : kHalfPatterns) {
    half h = __ushort_as_half(w);
    if (h.__x != w || h.code != w || __half_as_ushort(h) != w) return 3;
#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
    __half_raw hr = static_cast<__half_raw>(h);
    if (hr.x != w) return 4;
#endif
  }

  for (uint16_t w : kBf16Patterns) {
    __nv_bfloat16 b = __ushort_as_bfloat16(w);
    if (b.__x != w || b.code != w || __bfloat16_as_ushort(b) != w) return 5;
#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
    __nv_bfloat16_raw br = static_cast<__nv_bfloat16_raw>(b);
    if (br.x != w) return 6;
#endif
  }

  return 0;
}
