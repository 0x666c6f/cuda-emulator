// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/utility> (cuda::std::pair) construction, element access, cv/ref signatures,
// swap/comparisons, 32 runtime cases, and swapped-element & wrong-signature controls.
#pragma once

#include <cuda/std/cstdint>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

namespace libcudacxx_pair_cases {

using P = cuda::std::pair<uint32_t, uint64_t>;
using RefP = cuda::std::pair<uint32_t&, const uint64_t&>;
using RvalRefP = cuda::std::pair<uint32_t&, uint64_t&&>;

struct AccBox {
  uint64_t val;
  constexpr AccBox(uint32_t a, uint32_t b) noexcept : val(a * 100ull + b) {}
};

// Compile-time member, cv/ref, and constructor signatures:
static_assert(cuda::std::is_same_v<P::first_type, uint32_t>);
static_assert(cuda::std::is_same_v<P::second_type, uint64_t>);
static_assert(cuda::std::is_same_v<decltype((cuda::std::declval<P&>().first)), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype((cuda::std::declval<const P&>().first)), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype((cuda::std::declval<P&&>().second)), uint64_t&&>);
static_assert(cuda::std::is_same_v<decltype((cuda::std::declval<const P&&>().second)), const uint64_t&&>);

static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<P&>())), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<const P&>())), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<P&&>())), uint64_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<const P&&>())), const uint64_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint32_t>(cuda::std::declval<const P&>())), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint64_t>(cuda::std::declval<P&&>())), uint64_t&&>);

// Reference-holding pair signatures (shallow const on ref members + ref collapsing):
static_assert(cuda::std::is_same_v<decltype((cuda::std::declval<const RefP&>().first)), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype((cuda::std::declval<const RefP&>().second)), const uint64_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<const RefP&>())), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<RvalRefP&&>())), uint64_t&&>);

// make_pair decay & CTAD:
static_assert(cuda::std::is_same_v<decltype(cuda::std::make_pair(cuda::std::declval<const uint32_t&>(), uint64_t{1})), P>);
constexpr cuda::std::pair kCtad{uint32_t{7}, uint64_t{9}};
static_assert(cuda::std::is_same_v<decltype(kCtad), const P>);

// Compile-time wrong-signature controls:
#ifdef CUDA_EMU_PAIR_FAULT_MUTATE_CONST_FIRST
inline void bad_mutate_const(const P& p) { p.first = 1u; }
#endif

#ifdef CUDA_EMU_PAIR_FAULT_GET_OOB
inline uint32_t bad_get_oob(const P& p) { return cuda::std::get<2>(p); }
#endif

#ifdef CUDA_EMU_PAIR_FAULT_AMBIGUOUS_TYPE
inline uint32_t bad_ambig_pair() {
  cuda::std::pair<uint32_t, uint32_t> p{1u, 2u};
  return cuda::std::get<uint32_t>(p);
}
#endif

template <typename T> constexpr uint64_t ref_tag(T&) noexcept { return 1ull; }
template <typename T> constexpr uint64_t ref_tag(const T&) noexcept { return 2ull; }
template <typename T> constexpr uint64_t ref_tag(T&&) noexcept { return 3ull; }
template <typename T> constexpr uint64_t ref_tag(const T&&) noexcept { return 4ull; }

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  P mp{12u, 340ull};
  const P cp{15u, 670ull};

  switch (idx) {
    // Group 0: construction (0..7)
    case 0: {
      P z{};
      return z.first * 100ull + z.second;
    }
    case 1: return mp.first * 1000ull + mp.second;
    case 2: {
      P cpy(cp);
      return cpy.first * 1000ull + cpy.second;
    }
    case 3: {
      P src{21u, 430ull};
      P mv(cuda::std::move(src));
      return mv.first * 1000ull + mv.second;
    }
    case 4: {
      cuda::std::pair<uint16_t, uint32_t> small{uint16_t{9}, 88u};
      P conv(small);
      return conv.first * 1000ull + conv.second;
    }
    case 5: {
      const uint32_t a = 33u;
      auto made = cuda::std::make_pair(a, 550ull);
      return made.first * 1000ull + made.second;
    }
    case 6: return kCtad.first * 1000ull + kCtad.second;
    case 7: {
      cuda::std::pair<AccBox, AccBox> pw(
          cuda::std::piecewise_construct,
          cuda::std::forward_as_tuple(3u, 4u),
          cuda::std::forward_as_tuple(5u, 6u));
      return pw.first.val * 10000ull + pw.second.val;
    }

    // Group 1: element_access (8..15)
    case 8: {
#ifdef CUDA_EMU_PAIR_FAULT_SWAPPED_ELEMENT
      return mp.second * 1000ull + mp.first;
#else
      return mp.first * 1000ull + mp.second;
#endif
    }
    case 9: return cp.first * 1000ull + cp.second;
    case 10: return ref_tag(cuda::std::get<0>(mp)) * 1000ull + ref_tag(cuda::std::get<0>(cp)) * 100ull +
                    ref_tag(cuda::std::get<1>(cuda::std::move(mp))) * 10ull +
                    ref_tag(cuda::std::get<1>(cuda::std::move(cp)));
    case 11: return ref_tag(cuda::std::get<uint32_t>(mp)) * 1000ull + ref_tag(cuda::std::get<uint32_t>(cp)) * 100ull +
                    ref_tag(cuda::std::get<uint64_t>(cuda::std::move(mp))) * 10ull +
                    ref_tag(cuda::std::get<uint64_t>(cuda::std::move(cp)));
    case 12: {
      const auto [a, b] = cp;
      return a * 1000ull + b;
    }
    case 13: {
      auto& [a, b] = mp;
      a += 10u;
      b += 20ull;
      return mp.first * 1000ull + mp.second;
    }
    case 14: {
      constexpr P cx{44u, 880ull};
      return cuda::std::get<0>(cx) * 1000ull + cuda::std::get<1>(cx);
    }
    case 15: return cuda::std::get<uint32_t>(cp) * 1000ull + cuda::std::get<uint64_t>(cp);

    // Group 2: cv_and_refs (16..23)
    case 16: {
      uint32_t x = 5u;
      const uint64_t y = 60ull;
      RefP rp{x, y};
      rp.first = 55u;
      return x * 1000ull + rp.second;
    }
    case 17: {
      uint32_t x = 6u;
      const uint64_t y = 70ull;
      const RefP crp{x, y};
      crp.first = 66u;
      return x * 1000ull + ref_tag(crp.first) * 100ull + ref_tag(crp.second) * 10ull + crp.second;
    }
    case 18: {
      uint32_t x = 8u;
      uint64_t y = 90ull;
      RvalRefP rrp{x, cuda::std::move(y)};
      return ref_tag(cuda::std::get<0>(rrp)) * 1000ull +
             ref_tag(cuda::std::get<1>(cuda::std::move(rrp))) * 100ull +
             rrp.second;
    }
    case 19: {
      cuda::std::pair<const uint32_t, uint64_t> cfirst{19u, 200ull};
      cfirst.second += 5ull;
      return cfirst.first * 1000ull + cfirst.second;
    }
    case 20: {
      const uint32_t x = 25u;
      auto p = cuda::std::make_pair(x, 300ull);
      p.first = 26u;
      return p.first * 1000ull + p.second;
    }
    case 21: return cuda::std::tuple_size_v<const volatile P> * 100ull +
                    (cuda::std::is_const_v<cuda::std::tuple_element_t<0, const P>> ? 10ull : 0ull) +
                    (cuda::std::is_volatile_v<cuda::std::tuple_element_t<1, volatile P>> ? 1ull : 0ull);
    case 22: return ref_tag(mp.first) * 1000ull + ref_tag(cp.first) * 100ull +
                    ref_tag(cuda::std::move(mp).second) * 10ull + ref_tag(cuda::std::move(cp).second);
    case 23: {
      uint32_t x = 11u;
      const uint64_t y = 220ull;
      const RefP crp{x, y};
      return ref_tag(cuda::std::get<0>(crp)) * 100ull + ref_tag(cuda::std::get<1>(crp)) * 10ull + crp.first;
    }

    // Group 3: assign_swap_compare (24..31)
    case 24: {
      P dst{};
      dst = cp;
      return dst.first * 1000ull + dst.second;
    }
    case 25: {
      P src{71u, 820ull};
      P dst{};
      dst = cuda::std::move(src);
      return dst.first * 1000ull + dst.second;
    }
    case 26: {
      cuda::std::pair<uint16_t, uint32_t> small{uint16_t{4}, 56u};
      P dst{};
      dst = small;
      return dst.first * 1000ull + dst.second;
    }
    case 27: {
      P a{1u, 20ull}, b{3u, 40ull};
      a.swap(b);
      return a.first * 10000ull + a.second * 100ull + b.first * 10ull + b.second;
    }
    case 28: {
      P a{5u, 60ull}, b{7u, 80ull};
      cuda::std::swap(a, b);
      return a.first * 10000ull + a.second * 100ull + b.first * 10ull + b.second;
    }
    case 29: {
      const P p1{10u, 20ull}, p2{10u, 20ull}, p3{10u, 25ull}, p4{11u, 1ull};
      uint64_t bits = 0;
      if (p1 == p2) bits |= 1ull << 0;
      if (p1 != p3) bits |= 1ull << 1;
      if (p1 < p3)  bits |= 1ull << 2;
      if (p3 < p4)  bits |= 1ull << 3;
      if (p4 > p3)  bits |= 1ull << 4;
      if (p1 <= p2 && p4 >= p3) bits |= 1ull << 5;
      return bits;
    }
    case 30: {
      cuda::std::pair<P, P> nested{mp, cp};
      return nested.first.first * 10000ull + nested.second.second;
    }
    case 31: {
      uint32_t a = 0;
      uint64_t b = 0;
      cuda::std::tie(a, b) = cp;
      return a * 1000ull + b;
    }
  }
  return 0;
}

}  // namespace libcudacxx_pair_cases
