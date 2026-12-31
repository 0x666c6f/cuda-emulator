// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/array> compile-signature checks, wrong-signature controls,
// and 32 fixed-array runtime cases (const access, iteration, mutations/comparisons, zero-size).
#pragma once

#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

namespace libcudacxx_array_cases {

using Arr4 = cuda::std::array<uint32_t, 4>;
using Arr0 = cuda::std::array<uint32_t, 0>;

// Compile-time signature checks (const & non-const access, iterators, capacity, tuple protocol, zero-size):
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Arr4&>()[0]), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Arr4&>()[0]), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Arr4&>().front()), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Arr4&>().front()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Arr4&>().back()), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Arr4&>().back()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Arr4&>().data()), uint32_t*>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Arr4&>().data()), const uint32_t*>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Arr4&>().at(0)), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Arr4&>().at(0)), const uint32_t&>);

static_assert(noexcept(cuda::std::declval<const Arr4&>()[0]));
static_assert(noexcept(cuda::std::declval<const Arr4&>().front()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().back()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().data()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().size()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().max_size()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().empty()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().cbegin()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().cend()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().crbegin()));
static_assert(noexcept(cuda::std::declval<const Arr4&>().crend()));

static_assert(cuda::std::is_same_v<decltype(cuda::std::get<2>(cuda::std::declval<Arr4&>())), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<2>(cuda::std::declval<const Arr4&>())), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<2>(cuda::std::declval<Arr4&&>())), uint32_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<2>(cuda::std::declval<const Arr4&&>())), const uint32_t&&>);

static_assert(cuda::std::tuple_size_v<Arr4> == 4);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<3, Arr4>, uint32_t>);
static_assert(std::tuple_size_v<Arr4> == 4);
static_assert(cuda::std::is_same_v<std::tuple_element_t<1, Arr4>, uint32_t>);

// Zero-size specialization signatures:
static_assert(cuda::std::tuple_size_v<Arr0> == 0);
static_assert(std::tuple_size_v<Arr0> == 0);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Arr0&>().data()), uint32_t*>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Arr0&>().data()), const uint32_t*>);
static_assert(noexcept(cuda::std::declval<const Arr0&>().empty()));
static_assert(noexcept(cuda::std::declval<const Arr0&>().size()));
static_assert(noexcept(cuda::std::declval<Arr0&>().swap(cuda::std::declval<Arr0&>())));

// Deduction guide:
constexpr cuda::std::array kDeduced{11u, 22u, 33u, 44u};
static_assert(cuda::std::is_same_v<decltype(kDeduced), const Arr4>);
static_assert(kDeduced.front() == 11u && kDeduced.back() == 44u && kDeduced[2] == 33u);

// Compile-time wrong-signature controls:
#ifdef CUDA_EMU_ARRAY_FAULT_WRONG_SIG_GET_OOB
inline uint32_t bad_get_oob(const Arr4& a) { return cuda::std::get<4>(a); }
#endif

#ifdef CUDA_EMU_ARRAY_FAULT_WRONG_SIG_ZERO_GET
inline uint32_t bad_zero_get(const Arr0& a) { return cuda::std::get<0>(a); }
#endif

#ifdef CUDA_EMU_ARRAY_FAULT_WRONG_SIG_CONST_DATA
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Arr4&>().data()), uint32_t*>,
              "const array::data() must return const T*");
#endif

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  const Arr4 c4{10u, 20u, 30u, 40u};
  Arr4 m4{5u, 15u, 25u, 35u};
  const Arr0 cz0{};
  Arr0 mz0{};
  Arr0 mz1{};

  switch (idx) {
    // Group 0: const_access (0..7)
    case 0: return c4[0] + c4[1] * 100ull + c4[2] * 10000ull + c4[3] * 1000000ull;
    case 1: return (static_cast<uint64_t>(c4.front()) << 32) | c4.back();
    case 2: return static_cast<uint64_t>(c4.data()[1]) * 1000ull + c4.data()[3];
    case 3: return c4.at(2);
    case 4: return cuda::std::get<0>(c4) * 10ull + cuda::std::get<3>(c4);
    case 5: {
      const Arr4 tmp{7u, 8u, 9u, 10u};
      return cuda::std::get<2>(cuda::std::move(tmp));
    }
    case 6: {
      const auto [a, b, c, d] = c4;
      return a * 1ull + b * 2ull + c * 3ull + d * 4ull;
    }
    case 7: return kDeduced[0] + kDeduced[1] + kDeduced[2] + kDeduced[3];

    // Group 1: iteration (8..15)
    case 8: {
      uint64_t acc = 0, w = 1;
      for (auto it = m4.begin(); it != m4.end(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 9: {
      uint64_t acc = 0, w = 1;
      for (auto it = c4.cbegin(); it != c4.cend(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 10: {
      uint64_t acc = 0, w = 1;
#ifdef CUDA_EMU_ARRAY_FAULT_WRONG_ORDER
      for (auto it = m4.begin(); it != m4.end(); ++it, ++w) acc += (*it) * w;
#else
      for (auto it = m4.rbegin(); it != m4.rend(); ++it, ++w) acc += (*it) * w;
#endif
      return acc;
    }
    case 11: {
      uint64_t acc = 0, w = 1;
      for (auto it = c4.crbegin(); it != c4.crend(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 12: {
      uint64_t h = 0;
      for (uint32_t v : c4) h = h * 131ull + v;
      return h;
    }
    case 13: return static_cast<uint64_t>(c4.end() - c4.begin()) * 16ull +
                    static_cast<uint64_t>(c4.rend() - c4.rbegin());
    case 14: {
      for (auto it = m4.begin(); it != m4.end(); ++it) *it += 1u;
      return m4[0] + m4[1] * 100ull + m4[2] * 10000ull + m4[3] * 1000000ull;
    }
    case 15: return static_cast<uint64_t>(c4.size()) * 100ull + c4.max_size() * 10ull + (c4.empty() ? 1ull : 0ull);

    // Group 2: mutation_and_ops (16..23)
    case 16: {
      const uint32_t raw[4] = {3u, 6u, 9u, 12u};
      auto a = cuda::std::to_array(raw);
      return a[0] + a[1] * 100ull + a[2] * 10000ull + a[3] * 1000000ull;
    }
    case 17: {
      auto a = cuda::std::to_array<uint32_t>({4u, 8u, 12u, 16u});
      return a[0] + a[1] * 100ull + a[2] * 10000ull + a[3] * 1000000ull;
    }
    case 18: {
      m4.fill(77u);
      return m4[0] + m4[1] + m4[2] + m4[3];
    }
    case 19: {
      Arr4 b{100u, 200u, 300u, 400u};
      m4.swap(b);
      return m4[0] * 1000ull + b[3];
    }
    case 20: {
      Arr4 b{1u, 2u, 3u, 4u};
      cuda::std::swap(m4, b);
      return m4[2] * 1000ull + b[1];
    }
    case 21: {
      const Arr4 eq{10u, 20u, 30u, 40u};
      const Arr4 gt{10u, 20u, 31u, 0u};
      uint64_t bits = 0;
      if (c4 == eq) bits |= 1ull << 0;
      if (c4 != gt) bits |= 1ull << 1;
      if (c4 < gt)  bits |= 1ull << 2;
      if (c4 <= eq) bits |= 1ull << 3;
      if (gt > c4)  bits |= 1ull << 4;
      if (gt >= c4) bits |= 1ull << 5;
      return bits;
    }
    case 22: {
      cuda::std::get<1>(m4) = 99u;
      return m4[1];
    }
    case 23: return cuda::std::get<3>(Arr4{1u, 2u, 3u, 88u});

    // Group 3: zero_size (24..31)
    case 24: return (cz0.empty() ? 1ull : 0ull) + cz0.size() * 10ull + cz0.max_size() * 100ull;
    case 25: return (cz0.data() == nullptr ? 1ull : 0ull) + (mz0.data() == nullptr ? 2ull : 0ull);
    case 26: return (cz0.begin() == cz0.end() ? 1ull : 0ull) + (cz0.cbegin() == cz0.cend() ? 2ull : 0ull);
    case 27: return (cz0.rbegin() == cz0.rend() ? 1ull : 0ull) + (cz0.crbegin() == cz0.crend() ? 2ull : 0ull);
    case 28: {
      uint64_t count = 0;
      for (auto v : cz0) count += v + 1u;
      return count;
    }
    case 29: {
      mz0.fill(123u);
      mz0.swap(mz1);
      cuda::std::swap(mz0, mz1);
      return (mz0.empty() && mz1.empty()) ? 1ull : 0ull;
    }
    case 30: {
      uint64_t bits = 0;
      if (cz0 == mz0)    bits |= 1ull << 0;
      if (!(cz0 != mz0)) bits |= 1ull << 1;
      if (!(cz0 < mz0))  bits |= 1ull << 2;
      if (cz0 <= mz0)    bits |= 1ull << 3;
      if (!(cz0 > mz0))  bits |= 1ull << 4;
      if (cz0 >= mz0)    bits |= 1ull << 5;
      return bits;
    }
    case 31: return cuda::std::tuple_size_v<Arr0> + std::tuple_size_v<Arr0> + 7ull;
  }
  return 0;
}

}  // namespace libcudacxx_array_cases
