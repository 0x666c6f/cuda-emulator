// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/array> extent, const-element, nested, cv/reference, and free range accessor cases.
#pragma once

#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef __CUDACC__
#define CUDA_EMU_ARRAY_EXT_HD __host__ __device__
#else
#define CUDA_EMU_ARRAY_EXT_HD
#endif

namespace array_ext_checks {

using Arr1 = cuda::std::array<uint32_t, 1>;
using Arr5 = cuda::std::array<uint64_t, 5>;
using CArr4 = cuda::std::array<const uint32_t, 4>;
using CArr0 = cuda::std::array<const uint32_t, 0>;
using Mat2x3 = cuda::std::array<cuda::std::array<uint32_t, 3>, 2>;

// 1. Extent & layout compile-time signatures:
static_assert(sizeof(Arr1) == sizeof(uint32_t));
static_assert(sizeof(Arr5) == 5 * sizeof(uint64_t));
static_assert(sizeof(CArr4) == 4 * sizeof(uint32_t));
static_assert(sizeof(Mat2x3) == 6 * sizeof(uint32_t));
static_assert(alignof(CArr0) == alignof(uint32_t));

// 2. Const-element array & cv-qualified tuple trait signatures:
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CArr4&>()[0]), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CArr4&>().front()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CArr4&>().back()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CArr4&>().at(0)), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CArr4&>().data()), const uint32_t*>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<CArr4&>())), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<CArr4&&>())), const uint32_t&&>);

static_assert(cuda::std::tuple_size_v<const Arr5> == 5);
static_assert(cuda::std::tuple_size_v<volatile Arr5> == 5);
static_assert(cuda::std::tuple_size_v<const volatile Arr5> == 5);
static_assert(cuda::std::tuple_size_v<const volatile CArr0> == 0);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<2, const Arr5>, const uint64_t>);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<2, volatile Arr5>, volatile uint64_t>);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<2, const volatile Arr5>, const volatile uint64_t>);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<1, Mat2x3>, cuda::std::array<uint32_t, 3>>);

// Compile-time wrong-extent & const-element controls:
#ifdef CUDA_EMU_ARRAY_EXT_FAULT_WRONG_EXTENT_ASSIGN
inline void bad_extent_assign(cuda::std::array<uint32_t, 4>& d, const cuda::std::array<uint32_t, 5>& s) { d = s; }
#endif

#ifdef CUDA_EMU_ARRAY_EXT_FAULT_MUTATE_CONST_ELEM
inline void bad_mutate_const_elem(CArr4& a) { a[0] = 1u; }
#endif

#ifdef CUDA_EMU_ARRAY_EXT_FAULT_TOO_MANY_INIT
inline cuda::std::array<uint32_t, 3> bad_too_many() { return {1u, 2u, 3u, 4u}; }
#endif

template <typename T> CUDA_EMU_ARRAY_EXT_HD constexpr uint64_t ref_tag(T&) noexcept { return 1ull; }
template <typename T> CUDA_EMU_ARRAY_EXT_HD constexpr uint64_t ref_tag(const T&) noexcept { return 2ull; }
template <typename T> CUDA_EMU_ARRAY_EXT_HD constexpr uint64_t ref_tag(T&&) noexcept { return 3ull; }
template <typename T> CUDA_EMU_ARRAY_EXT_HD constexpr uint64_t ref_tag(const T&&) noexcept { return 4ull; }

CUDA_EMU_ARRAY_EXT_HD inline uint64_t eval_case(int idx) noexcept {
  Arr1 a1{77u};
  Arr5 a5{10ull, 20ull, 30ull, 40ull, 50ull};
  CArr4 ca4{11u, 22u, 33u, 44u};
  CArr0 ca0{};
  Mat2x3 m23{{{1u, 2u, 3u}, {4u, 5u, 6u}}};

  switch (idx) {
    // Group 0: single_and_const_elem (0..7)
    case 0: return a1.front() * 1000ull + a1.back() * 10ull + (&a1.front() == &a1.back() && a1.data() == &a1[0] ? 1ull : 0ull);
    case 1: return static_cast<uint64_t>(a1.end() - a1.begin()) * 100ull + a1.size() * 10ull + (a1.empty() ? 1ull : 0ull);
    case 2: return ca4.front() * 1000ull + ca4.back() * 10ull + ca4.at(2);
    case 3: return ref_tag(ca4[0]) * 1000ull + ref_tag(ca4.front()) * 100ull +
                   ref_tag(cuda::std::get<1>(ca4)) * 10ull + ref_tag(cuda::std::get<1>(cuda::std::move(ca4)));
    case 4: {
      uint64_t acc = 0, w = 1;
      for (auto it = ca4.begin(); it != ca4.end(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 5: {
      uint64_t acc = 0, w = 1;
      for (auto it = ca4.rbegin(); it != ca4.rend(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 6: return (ca0.empty() ? 1ull : 0ull) + (ca0.data() == nullptr ? 2ull : 0ull) +
                   (ca0.begin() == ca0.end() ? 4ull : 0ull);
    case 7: return static_cast<uint64_t>(sizeof(Arr1)) * 10000ull +
                   static_cast<uint64_t>(sizeof(Arr5)) * 100ull +
                   static_cast<uint64_t>(sizeof(Mat2x3));

    // Group 1: free_range_accessors (8..15)
    case 8:  return cuda::std::size(a5) * 100ull + static_cast<uint64_t>(cuda::std::ssize(a5)) * 10ull +
                    (cuda::std::empty(a5) ? 1ull : 0ull);
    case 9:  return cuda::std::size(ca0) * 100ull + static_cast<uint64_t>(cuda::std::ssize(ca0)) * 10ull +
                    (cuda::std::empty(ca0) ? 1ull : 0ull);
    case 10: return (cuda::std::data(ca4) == ca4.data() ? 1ull : 0ull) +
                    (cuda::std::data(a5) == &a5[0] ? 2ull : 0ull) +
                    (cuda::std::data(ca0) == nullptr ? 4ull : 0ull);
    case 11: {
      uint64_t acc = 0, w = 1;
      for (auto it = cuda::std::cbegin(a5); it != cuda::std::cend(a5); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 12: {
      uint64_t acc = 0, w = 1;
      for (auto it = cuda::std::crbegin(a5); it != cuda::std::crend(a5); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 13: return static_cast<uint64_t>(cuda::std::distance(cuda::std::begin(a5), cuda::std::end(a5))) * 100ull +
                    *cuda::std::next(cuda::std::begin(a5), 3);
    case 14: return *cuda::std::prev(cuda::std::end(a5), 2) * 100ull + *cuda::std::begin(ca4);
    case 15: return cuda::std::size(m23) * 100ull + cuda::std::size(m23[0]) * 10ull + cuda::std::size(a1);

    // Group 2: extents_and_nested (16..23)
    case 16: {
      uint64_t acc = 0;
#ifdef CUDA_EMU_ARRAY_EXT_FAULT_OFF_BY_ONE
      for (size_t i = 0; i + 1 < a5.size(); ++i) acc += a5[i] * (i + 1);
#else
      for (size_t i = 0; i < a5.size(); ++i) acc += a5[i] * (i + 1);
#endif
      return acc;
    }
    case 17: {
      uint64_t acc = 0, w = 1;
      for (size_t r = 0; r < m23.size(); ++r) {
        for (size_t c = 0; c < m23[r].size(); ++c, ++w) acc += m23[r][c] * w;
      }
      return acc;
    }
    case 18: {
      const uint32_t* flat = m23[0].data();
      uint64_t acc = 0;
      for (size_t i = 0; i < 6; ++i) acc += flat[i] * (i + 1);
      return acc;
    }
    case 19: return cuda::std::get<1>(cuda::std::get<1>(m23)) * 100ull +
                    cuda::std::get<2>(cuda::std::get<0>(m23));
    case 20: {
      m23[1][2] = 99u;
      return m23.back().back() * 100ull + m23.front().front();
    }
    case 21: {
      cuda::std::array<uint32_t, 3> row{7u, 8u, 9u};
      m23[0].swap(row);
      return m23[0][0] * 1000ull + m23[0][2] * 10ull + row[2];
    }
    case 22: {
      const auto [r0, r1] = m23;
      return r0[0] * 1000ull + r0[2] * 100ull + r1[0] * 10ull + r1[2];
    }
    case 23: {
      const Mat2x3 m2{{{1u, 2u, 3u}, {4u, 5u, 7u}}};
      return (m23 < m2 ? 1ull : 0ull) + (m23 != m2 ? 2ull : 0ull) + (m2 > m23 ? 4ull : 0ull);
    }

    // Group 3: cv_and_ref_qualifiers (24..31)
    case 24: return ref_tag(a5[0]) * 1000ull + ref_tag(cuda::std::as_const(a5)[0]) * 100ull +
                    ref_tag(cuda::std::get<0>(cuda::std::move(a5))) * 10ull +
                    ref_tag(cuda::std::get<0>(cuda::std::move(cuda::std::as_const(a5))));
    case 25: return cuda::std::tuple_size_v<const Arr5> * 100ull +
                    cuda::std::tuple_size_v<volatile Arr5> * 10ull +
                    cuda::std::tuple_size_v<const volatile Arr5>;
    case 26: return (cuda::std::is_const_v<cuda::std::tuple_element_t<0, const Arr5>> ? 1ull : 0ull) +
                    (cuda::std::is_volatile_v<cuda::std::tuple_element_t<0, volatile Arr5>> ? 2ull : 0ull) +
                    (cuda::std::is_const_v<cuda::std::tuple_element_t<0, const volatile Arr5>> &&
                     cuda::std::is_volatile_v<cuda::std::tuple_element_t<0, const volatile Arr5>> ? 4ull : 0ull);
    case 27: return ref_tag(m23[0]) * 1000ull + ref_tag(cuda::std::as_const(m23)[0]) * 100ull +
                    ref_tag(cuda::std::get<0>(cuda::std::move(m23))) * 10ull +
                    ref_tag(cuda::std::get<0>(cuda::std::move(cuda::std::as_const(m23))));
    case 28: {
      const uint32_t raw[3] = {13u, 26u, 39u};
      auto a = cuda::std::to_array(raw);
      return a.size() * 1000ull + a.front() * 10ull + a.back();
    }
    case 29: {
      constexpr cuda::std::array<uint16_t, 3> c3{2u, 4u, 6u};
      return c3.at(0) * 100ull + c3.at(1) * 10ull + c3.at(2);
    }
    case 30: {
      Arr5 b5{};
      b5.fill(9ull);
      return b5[0] + b5[1] + b5[2] + b5[3] + b5[4];
    }
    case 31: return cuda::std::tuple_size_v<Mat2x3> * 100ull +
                    cuda::std::tuple_size_v<cuda::std::tuple_element_t<0, Mat2x3>> * 10ull +
                    cuda::std::tuple_size_v<CArr0>;
  }
  return 0;
}

}  // namespace array_ext_checks
