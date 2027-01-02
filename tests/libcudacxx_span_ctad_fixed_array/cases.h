// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/span> class template argument deduction (CTAD) for cv-qualified
// fixed C arrays and cuda::std::array.
#pragma once

#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

namespace span_ctad_fixed_array_checks {

struct alignas(8) Item {
  uint32_t id;
  uint32_t val;
};
static_assert(sizeof(Item) == 8);

// 1. Exact compile-time CTAD for cv-qualified fixed C arrays:
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<Item (&)[6]>()}),
                                   cuda::std::span<Item, 6>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<const Item (&)[6]>()}),
                                   cuda::std::span<const Item, 6>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<volatile uint32_t (&)[4]>()}),
                                   cuda::std::span<volatile uint32_t, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<const volatile uint32_t (&)[4]>()}),
                                   cuda::std::span<const volatile uint32_t, 4>>);
static_assert(decltype(cuda::std::span{cuda::std::declval<const Item (&)[6]>() })::extent == 6);
static_assert(decltype(cuda::std::span{cuda::std::declval<const Item (&)[6]>() })::extent !=
              cuda::std::dynamic_extent);

// 2. Exact compile-time CTAD for cv-qualified cuda::std::array:
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<cuda::std::array<Item, 4>&>()}),
                                   cuda::std::span<Item, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<const cuda::std::array<Item, 4>&>()}),
                                   cuda::std::span<const Item, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<cuda::std::array<const Item, 4>&>()}),
                                   cuda::std::span<const Item, 4>>);
static_assert(
    cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<const cuda::std::array<const Item, 4>&>()}),
                         cuda::std::span<const Item, 4>>);
static_assert(
    cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<cuda::std::array<volatile uint32_t, 3>&>()}),
                         cuda::std::span<volatile uint32_t, 3>>);
static_assert(
    cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<const cuda::std::array<volatile uint32_t, 3>&>()}),
                         cuda::std::span<const volatile uint32_t, 3>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<cuda::std::array<uint32_t, 0>&>()}),
                                   cuda::std::span<uint32_t, 0>>);
static_assert(
    cuda::std::is_same_v<decltype(cuda::std::span{cuda::std::declval<const cuda::std::array<uint32_t, 0>&>()}),
                         cuda::std::span<const uint32_t, 0>>);

// 3. Exact byte-view static extents on CTAD-deduced spans:
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(
                                       cuda::std::span{cuda::std::declval<const Item (&)[6]>()})),
                                   cuda::std::span<const cuda::std::byte, 48>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(
                                       cuda::std::span{cuda::std::declval<const cuda::std::array<Item, 4>&>()})),
                                   cuda::std::span<const cuda::std::byte, 32>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(
                                       cuda::std::span{cuda::std::declval<Item (&)[6]>()})),
                                   cuda::std::span<cuda::std::byte, 48>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(
                                       cuda::std::span{cuda::std::declval<const cuda::std::array<uint32_t, 0>&>()})),
                                   cuda::std::span<const cuda::std::byte, 0>>);

// 4. Negative compile-time controls:
#ifdef CUDA_EMU_SPANCTAD_FAULT_DROP_CONST_C_ARRAY
inline cuda::std::span<Item, 6> bad_drop_const_c_array(const Item (&a)[6]) { return cuda::std::span{a}; }
#endif

#ifdef CUDA_EMU_SPANCTAD_FAULT_DROP_CONST_STD_ARRAY
inline cuda::std::span<Item, 4> bad_drop_const_std_array(const cuda::std::array<Item, 4>& a) {
  return cuda::std::span{a};
}
#endif

#ifdef CUDA_EMU_SPANCTAD_FAULT_EXPECT_DYNAMIC_EXTENT
static_assert(decltype(cuda::std::span{cuda::std::declval<const Item (&)[6]>() })::extent ==
              cuda::std::dynamic_extent);
#endif

#ifdef __CUDACC__
#define SPAN_CTAD_HD __host__ __device__
#else
#define SPAN_CTAD_HD
#endif

template <class T, size_t E, class BaseT>
SPAN_CTAD_HD inline uint64_t pack_ctad(cuda::std::span<T, E> s, const volatile BaseT* expected_ptr,
                                       uint64_t checksum) noexcept {
  const uint64_t is_static = (E != cuda::std::dynamic_extent) ? 1ull : 0ull;
  const uint64_t cv_tag = (cuda::std::is_const_v<T> ? 1ull : 0ull) + (cuda::std::is_volatile_v<T> ? 2ull : 0ull);
  const uint64_t ext_val = (E != cuda::std::dynamic_extent) ? static_cast<uint64_t>(E) : 99ull;
  const uint64_t ptr_eq = (static_cast<const volatile void*>(s.data()) == static_cast<const volatile void*>(expected_ptr))
                              ? 1ull
                              : 0ull;
  return is_static * 1000000000000ull + cv_tag * 100000000000ull + ext_val * 1000000000ull +
         static_cast<uint64_t>(s.size()) * 10000000ull + static_cast<uint64_t>(s.size_bytes()) * 100000ull +
         ptr_eq * 10000ull + (checksum & 0x1FFFull);
}

SPAN_CTAD_HD inline uint64_t sum_items(const Item* p, size_t n) noexcept {
  uint64_t acc = 0;
  for (size_t i = 0; i < n; ++i) acc += p[i].id * 3ull + p[i].val;
  return acc;
}

template <class B, size_t E>
SPAN_CTAD_HD inline uint64_t sum_bytes_static(cuda::std::span<B, E> s) noexcept {
  uint64_t acc = 0;
  for (size_t i = 0; i < s.size(); ++i) acc += cuda::std::to_integer<uint64_t>(s[i]);
  return acc;
}

SPAN_CTAD_HD inline uint64_t eval_case(int idx) noexcept {
  Item buf[6] = {{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {6, 60}};
  const Item cbuf[6] = {{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {6, 60}};
  volatile uint32_t vbuf[4] = {11u, 22u, 33u, 44u};
  const volatile uint32_t cvbuf[4] = {15u, 25u, 35u, 45u};
  const int16_t csbuf[5] = {1, 2, 3, 4, 5};
  uint8_t bbuf[7] = {3, 5, 7, 11, 13, 17, 19};
  const uint8_t cbbuf[1] = {42};

  cuda::std::array<Item, 4> a4 = {{{1, 7}, {2, 8}, {3, 9}, {4, 10}}};
  const cuda::std::array<Item, 4> ca4 = {{{1, 7}, {2, 8}, {3, 9}, {4, 10}}};
  cuda::std::array<const Item, 4> ac4 = {{{1, 7}, {2, 8}, {3, 9}, {4, 10}}};
  const cuda::std::array<const Item, 4> cac4 = {{{1, 7}, {2, 8}, {3, 9}, {4, 10}}};
  cuda::std::array<volatile uint32_t, 3> av3 = {{100u, 200u, 300u}};
  const cuda::std::array<volatile uint32_t, 3> cav3 = {{101u, 201u, 301u}};
  cuda::std::array<uint32_t, 0> a0 = {};
  const cuda::std::array<uint32_t, 0> ca0 = {};

  switch (idx) {
    // Group 0: c_array_cv_ctad (0..7)
    case 0: {
#ifdef CUDA_EMU_SPANCTAD_FAULT_DYNAMIC_EXTENT
      cuda::std::span<const Item> s{cbuf, 6};
#else
      cuda::std::span s{cbuf};
#endif
      return pack_ctad(s, cbuf, sum_items(s.data(), s.size()));
    }
    case 1: {
      cuda::std::span s{buf};
      return pack_ctad(s, buf, sum_items(s.data(), s.size()));
    }
    case 2: {
      cuda::std::span s{vbuf};
      uint64_t acc = 0;
      for (size_t i = 0; i < s.size(); ++i) acc += s[i];
      return pack_ctad(s, vbuf, acc);
    }
    case 3: {
      cuda::std::span s{cvbuf};
      uint64_t acc = 0;
      for (size_t i = 0; i < s.size(); ++i) acc += s[i];
      return pack_ctad(s, cvbuf, acc);
    }
    case 4: {
      cuda::std::span s{csbuf};
      uint64_t acc = 0;
      for (size_t i = 0; i < s.size(); ++i) acc += static_cast<uint64_t>(s[i]);
      return pack_ctad(s, csbuf, acc);
    }
    case 5: {
      cuda::std::span s{bbuf};
      uint64_t acc = 0;
      for (size_t i = 0; i < s.size(); ++i) acc += s[i];
      return pack_ctad(s, bbuf, acc);
    }
    case 6: {
      cuda::std::span s{cbbuf};
      return pack_ctad(s, cbbuf, s[0]);
    }
    case 7: {
      cuda::std::span s{buf};
      s[2].val = 99u;
      return pack_ctad(s, buf, buf[2].val + sum_items(buf, 6));
    }

    // Group 1: cuda_array_cv_ctad (8..15)
    case 8: {
      cuda::std::span s{a4};
      return pack_ctad(s, a4.data(), sum_items(s.data(), s.size()));
    }
    case 9: {
      cuda::std::span s{ca4};
      return pack_ctad(s, ca4.data(), sum_items(s.data(), s.size()));
    }
    case 10: {
      cuda::std::span s{ac4};
      return pack_ctad(s, ac4.data(), sum_items(s.data(), s.size()));
    }
    case 11: {
      cuda::std::span s{cac4};
      return pack_ctad(s, cac4.data(), sum_items(s.data(), s.size()));
    }
    case 12: {
      cuda::std::span s{av3};
      uint64_t acc = 0;
      for (size_t i = 0; i < s.size(); ++i) acc += s[i];
      return pack_ctad(s, av3.data(), acc);
    }
    case 13: {
      cuda::std::span s{cav3};
      uint64_t acc = 0;
      for (size_t i = 0; i < s.size(); ++i) acc += s[i];
      return pack_ctad(s, cav3.data(), acc);
    }
    case 14: {
      cuda::std::span s{a0};
      return pack_ctad(s, a0.data(), s.empty() ? 1ull : 0ull);
    }
    case 15: {
      cuda::std::span s{ca0};
      return pack_ctad(s, ca0.data(), s.empty() ? 1ull : 0ull);
    }

    // Group 2: ctad_bytes_and_pointer_identity (16..23)
    case 16: {
      auto bs = cuda::std::as_bytes(cuda::std::span{cbuf});
      return pack_ctad(bs, reinterpret_cast<const cuda::std::byte*>(cbuf), sum_bytes_static(bs));
    }
    case 17: {
      auto bs = cuda::std::as_bytes(cuda::std::span{ca4});
      return pack_ctad(bs, reinterpret_cast<const cuda::std::byte*>(ca4.data()), sum_bytes_static(bs));
    }
    case 18: {
      auto wb = cuda::std::as_writable_bytes(cuda::std::span{buf});
      wb[0] = cuda::std::byte{0x7Au};
      return pack_ctad(wb, reinterpret_cast<const cuda::std::byte*>(buf), buf[0].id);
    }
    case 19: {
      auto wb = cuda::std::as_writable_bytes(cuda::std::span{a4});
      wb[0] = cuda::std::byte{0x5Cu};
      return pack_ctad(wb, reinterpret_cast<const cuda::std::byte*>(a4.data()), a4[0].id);
    }
    case 20: {
      auto bs = cuda::std::as_bytes(cuda::std::span{csbuf});
      return pack_ctad(bs, reinterpret_cast<const cuda::std::byte*>(csbuf), sum_bytes_static(bs));
    }
    case 21: {
      auto bs = cuda::std::as_bytes(cuda::std::span{ca0});
      return pack_ctad(bs, reinterpret_cast<const cuda::std::byte*>(ca0.data()), bs.empty() ? 1ull : 0ull);
    }
    case 22: {
      cuda::std::span s_paren(buf);
      cuda::std::span s_brace{buf};
      static_assert(cuda::std::is_same_v<decltype(s_paren), decltype(s_brace)>);
      return pack_ctad(s_paren, s_brace.data(), sum_items(s_paren.data(), s_paren.size()));
    }
    case 23: {
      cuda::std::span s_paren(ca4);
      cuda::std::span s_brace{ca4};
      static_assert(cuda::std::is_same_v<decltype(s_paren), decltype(s_brace)>);
      return pack_ctad(s_paren, s_brace.data(), sum_items(s_paren.data(), s_paren.size()));
    }

    // Group 3: ctad_deduced_traits_and_subarray (24..31)
    case 24: {
      const uint32_t mat[2][3] = {{1, 2, 3}, {4, 5, 6}};
      cuda::std::span s{mat[1]};
      return pack_ctad(s, mat[1], s[0] + s[1] + s[2]);
    }
    case 25: {
      const uint32_t mat[2][3] = {{1, 2, 3}, {4, 5, 6}};
      cuda::std::span s{mat};
      return pack_ctad(s, mat, s[0][0] + s[1][2]);
    }
    case 26: {
      cuda::std::array<cuda::std::array<uint16_t, 3>, 2> nested = {{{{1, 2, 3}}, {{7, 8, 9}}}};
      cuda::std::span s{nested[1]};
      return pack_ctad(s, nested[1].data(), s[0] + s[1] + s[2]);
    }
    case 27: {
      const cuda::std::array<cuda::std::array<uint16_t, 3>, 2> cnested = {{{{1, 2, 3}}, {{7, 8, 9}}}};
      cuda::std::span s{cnested[1]};
      return pack_ctad(s, cnested[1].data(), s[0] + s[1] + s[2]);
    }
    case 28: {
      cuda::std::span s1{ca4};
      cuda::std::span s2{s1};
      static_assert(cuda::std::is_same_v<decltype(s2), cuda::std::span<const Item, 4>>);
      return pack_ctad(s2, ca4.data(), sum_items(s2.data(), s2.size()));
    }
    case 29: {
      const Item (&cref)[6] = buf;
      cuda::std::span s{cref};
      static_assert(cuda::std::is_same_v<decltype(s), cuda::std::span<const Item, 6>>);
      return pack_ctad(s, buf, sum_items(s.data(), s.size()));
    }
    case 30: {
      const cuda::std::array<Item, 4>& caref = a4;
      cuda::std::span s{caref};
      static_assert(cuda::std::is_same_v<decltype(s), cuda::std::span<const Item, 4>>);
      return pack_ctad(s, a4.data(), sum_items(s.data(), s.size()));
    }
    case 31: {
      cuda::std::array<uint32_t, 6> a6 = {{1, 2, 3, 4, 5, 6}};
      cuda::std::span sm{a6};
      sm[5] = 0x1122u;
      const auto& ca6 = a6;
      auto bs = cuda::std::as_bytes(cuda::std::span{ca6});
      return pack_ctad(bs, reinterpret_cast<const cuda::std::byte*>(a6.data()), sum_bytes_static(bs));
    }
  }
  return 0;
}

}  // namespace span_ctad_fixed_array_checks
