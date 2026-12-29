// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/tuple> trait checks (tuple_size, tuple_element across cv-qualifiers),
// get<I>/get<T> overload checks across cv/ref value categories (&, const&, &&, const&&),
// 32 runtime cases, and wrong-overload controls.
#pragma once

#include <cuda/std/cstdint>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

namespace libcudacxx_tuple_cases {

using Tup3 = cuda::std::tuple<uint32_t, uint64_t, uint16_t>;
using Tup0 = cuda::std::tuple<>;
using Pair2 = cuda::std::pair<uint32_t, uint64_t>;
using RefTup = cuda::std::tuple<uint32_t&, const uint32_t&, uint32_t&&>;

// 1. tuple_size / tuple_size_v across all cv-qualifiers:
static_assert(cuda::std::tuple_size_v<Tup3> == 3);
static_assert(cuda::std::tuple_size_v<const Tup3> == 3);
static_assert(cuda::std::tuple_size_v<volatile Tup3> == 3);
static_assert(cuda::std::tuple_size_v<const volatile Tup3> == 3);
static_assert(cuda::std::tuple_size_v<Tup0> == 0);
static_assert(cuda::std::tuple_size_v<const volatile Tup0> == 0);
static_assert(cuda::std::tuple_size_v<Pair2> == 2);
static_assert(cuda::std::tuple_size_v<const volatile Pair2> == 2);
static_assert(std::tuple_size_v<const Tup3> == 3);
static_assert(std::tuple_size_v<const Pair2> == 2);

// 2. tuple_element / tuple_element_t cv-qualifier propagation:
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<0, Tup3>, uint32_t>);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<1, const Tup3>, const uint64_t>);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<2, volatile Tup3>, volatile uint16_t>);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<0, const volatile Tup3>, const volatile uint32_t>);
static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<1, const volatile Pair2>, const volatile uint64_t>);
static_assert(cuda::std::is_same_v<std::tuple_element_t<1, const Tup3>, const uint64_t>);

// 3. Index-based cuda::std::get<I> across all 4 value categories + noexcept:
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<Tup3&>())), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<const Tup3&>())), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<Tup3&&>())), uint32_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<const Tup3&&>())), const uint32_t&&>);
static_assert(noexcept(cuda::std::get<0>(cuda::std::declval<Tup3&>())));
static_assert(noexcept(cuda::std::get<0>(cuda::std::declval<const Tup3&>())));
static_assert(noexcept(cuda::std::get<0>(cuda::std::declval<Tup3&&>())));
static_assert(noexcept(cuda::std::get<0>(cuda::std::declval<const Tup3&&>())));

static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<Pair2&>())), uint64_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<const Pair2&>())), const uint64_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<Pair2&&>())), uint64_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<const Pair2&&>())), const uint64_t&&>);

// 4. Type-based cuda::std::get<T> across all 4 value categories + noexcept:
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint64_t>(cuda::std::declval<Tup3&>())), uint64_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint64_t>(cuda::std::declval<const Tup3&>())), const uint64_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint64_t>(cuda::std::declval<Tup3&&>())), uint64_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint64_t>(cuda::std::declval<const Tup3&&>())), const uint64_t&&>);
static_assert(noexcept(cuda::std::get<uint64_t>(cuda::std::declval<Tup3&>())));
static_assert(noexcept(cuda::std::get<uint64_t>(cuda::std::declval<const Tup3&&>())));

static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint32_t>(cuda::std::declval<Pair2&>())), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint32_t>(cuda::std::declval<const Pair2&>())), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint32_t>(cuda::std::declval<Pair2&&>())), uint32_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint32_t>(cuda::std::declval<const Pair2&&>())), const uint32_t&&>);

// 5. Reference-collapsing on reference-holding tuple:
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<const RefTup&>())), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<1>(cuda::std::declval<RefTup&&>())), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<2>(cuda::std::declval<RefTup&>())), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<2>(cuda::std::declval<RefTup&&>())), uint32_t&&>);

// Compile-time wrong-overload controls:
#ifdef CUDA_EMU_TUPLE_FAULT_AMBIGUOUS_TYPE
inline uint32_t bad_ambig() {
  cuda::std::tuple<uint32_t, uint32_t> t{1u, 2u};
  return cuda::std::get<uint32_t>(t);
}
#endif

#ifdef CUDA_EMU_TUPLE_FAULT_MISSING_TYPE
inline double bad_missing(const Tup3& t) {
  return cuda::std::get<double>(t);
}
#endif

#ifdef CUDA_EMU_TUPLE_FAULT_CONST_TO_MUT
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<0>(cuda::std::declval<const Tup3&>())), uint32_t&>,
              "const tuple get<0> must not return mutable ref");
#endif

#ifdef CUDA_EMU_TUPLE_FAULT_RVAL_TO_LVAL
static_assert(cuda::std::is_same_v<decltype(cuda::std::get<uint32_t>(cuda::std::declval<Tup3&&>())), uint32_t&>,
              "rvalue tuple get<T> must return rvalue ref");
#endif

// Value-category overload dispatch taggers: 1=T&, 2=const T&, 3=T&&, 4=const T&&
template <typename T>
constexpr uint64_t ref_tag(T&) noexcept { return 1ull; }

template <typename T>
constexpr uint64_t ref_tag(const T&) noexcept { return 2ull; }

template <typename T>
constexpr uint64_t ref_tag(T&&) noexcept { return 3ull; }

template <typename T>
constexpr uint64_t ref_tag(const T&&) noexcept { return 4ull; }

struct Box {
  uint64_t sum;
  constexpr Box(uint32_t a, uint64_t b, uint16_t c) noexcept : sum(a + b + c) {}
};

struct ApplySum {
  constexpr uint64_t operator()(uint32_t a, uint64_t b, uint16_t c) const noexcept {
    return a * 1000ull + b + c;
  }
};

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  Tup3 mt{10u, 200ull, uint16_t{3}};
  const Tup3 ct{11u, 201ull, uint16_t{4}};
  Pair2 mp{30u, 400ull};
  const Pair2 cp{31u, 401ull};

  switch (idx) {
    // Group 0: traits_and_cv (0..7)
    case 0: return cuda::std::tuple_size_v<Tup3> + cuda::std::tuple_size_v<const Tup3> * 10ull;
    case 1: return cuda::std::tuple_size_v<volatile Tup3> + cuda::std::tuple_size_v<const volatile Tup3> * 10ull;
    case 2: return cuda::std::tuple_size_v<Tup0> + cuda::std::tuple_size_v<const volatile Tup0> * 10ull + 5ull;
    case 3: return cuda::std::tuple_size_v<Pair2> + cuda::std::tuple_size_v<const volatile Pair2> * 10ull;
    case 4: return cuda::std::is_const_v<cuda::std::tuple_element_t<1, const Tup3>> ? 11ull : 0ull;
    case 5: return cuda::std::is_volatile_v<cuda::std::tuple_element_t<2, volatile Tup3>> ? 22ull : 0ull;
    case 6: {
      using CV = cuda::std::tuple_element_t<0, const volatile Tup3>;
      return (cuda::std::is_const_v<CV> && cuda::std::is_volatile_v<CV>) ? 33ull : 0ull;
    }
    case 7: {
      auto cat = cuda::std::tuple_cat(mt, cp);
      return cuda::std::tuple_size_v<decltype(cat)> * 1000ull + cuda::std::get<4>(cat);
    }

    // Group 1: get_index_overloads (8..15)
    case 8:  return ref_tag(cuda::std::get<0>(mt)) * 1000ull + cuda::std::get<0>(mt);
    case 9:  return ref_tag(cuda::std::get<0>(ct)) * 1000ull + cuda::std::get<0>(ct);
    case 10: return ref_tag(cuda::std::get<1>(cuda::std::move(mt))) * 1000ull + cuda::std::get<1>(mt);
    case 11: return ref_tag(cuda::std::get<2>(cuda::std::move(ct))) * 1000ull + cuda::std::get<2>(ct);
    case 12: return ref_tag(cuda::std::get<0>(mp)) * 1000ull + cuda::std::get<0>(mp);
    case 13: return ref_tag(cuda::std::get<0>(cp)) * 1000ull + cuda::std::get<0>(cp);
    case 14: return ref_tag(cuda::std::get<1>(cuda::std::move(mp))) * 1000ull + cuda::std::get<1>(mp);
    case 15: return ref_tag(cuda::std::get<1>(cuda::std::move(cp))) * 1000ull + cuda::std::get<1>(cp);

    // Group 2: get_type_overloads (16..23)
    case 16: return ref_tag(cuda::std::get<uint32_t>(mt)) * 1000ull + cuda::std::get<uint32_t>(mt);
    case 17: return ref_tag(cuda::std::get<uint32_t>(ct)) * 1000ull + cuda::std::get<uint32_t>(ct);
    case 18: {
#ifdef CUDA_EMU_TUPLE_FAULT_WRONG_OVERLOAD
      const Tup3& wrong_ref = mt;
      return ref_tag(cuda::std::get<uint64_t>(wrong_ref)) * 1000ull + cuda::std::get<uint64_t>(mt);
#else
      return ref_tag(cuda::std::get<uint64_t>(cuda::std::move(mt))) * 1000ull + cuda::std::get<uint64_t>(mt);
#endif
    }
    case 19: return ref_tag(cuda::std::get<uint16_t>(cuda::std::move(ct))) * 1000ull + cuda::std::get<uint16_t>(ct);
    case 20: return ref_tag(cuda::std::get<uint32_t>(mp)) * 1000ull + cuda::std::get<uint32_t>(mp);
    case 21: return ref_tag(cuda::std::get<uint32_t>(cp)) * 1000ull + cuda::std::get<uint32_t>(cp);
    case 22: return ref_tag(cuda::std::get<uint64_t>(cuda::std::move(mp))) * 1000ull + cuda::std::get<uint64_t>(mp);
    case 23: return ref_tag(cuda::std::get<uint64_t>(cuda::std::move(cp))) * 1000ull + cuda::std::get<uint64_t>(cp);

    // Group 3: ref_tuples_and_apply (24..31)
    case 24: {
      uint32_t a = 0;
      uint16_t c = 0;
      cuda::std::tie(a, cuda::std::ignore, c) = ct;
      return a * 100ull + c;
    }
    case 25: {
      uint32_t x = 7u;
      const uint32_t y = 8u;
      uint32_t z = 9u;
      RefTup rt{x, y, cuda::std::move(z)};
      cuda::std::get<0>(rt) = 77u;
      return x * 100ull + cuda::std::get<1>(rt) * 10ull + cuda::std::get<2>(rt);
    }
    case 26: {
      uint32_t x = 1u;
      const uint32_t y = 2u;
      uint32_t z = 3u;
      const RefTup crt{x, y, cuda::std::move(z)};
      return ref_tag(cuda::std::get<0>(crt)) * 100ull +
             ref_tag(cuda::std::get<1>(crt)) * 10ull +
             ref_tag(cuda::std::get<2>(crt));
    }
    case 27: {
      uint32_t x = 1u;
      const uint32_t y = 2u;
      uint32_t z = 3u;
      RefTup rt{x, y, cuda::std::move(z)};
      return ref_tag(cuda::std::get<0>(cuda::std::move(rt))) * 100ull +
             ref_tag(cuda::std::get<1>(cuda::std::move(rt))) * 10ull +
             ref_tag(cuda::std::get<2>(cuda::std::move(rt)));
    }
    case 28: {
      uint32_t lv = 42u;
      auto ft = cuda::std::forward_as_tuple(lv, uint64_t{99ull});
      return ref_tag(cuda::std::get<0>(ft)) * 1000ull +
             ref_tag(cuda::std::get<1>(cuda::std::move(ft))) * 100ull +
             cuda::std::get<0>(ft);
    }
    case 29: return cuda::std::apply(ApplySum{}, ct);
    case 30: {
      auto box = cuda::std::make_from_tuple<Box>(mt);
      return box.sum;
    }
    case 31: {
      const auto [a, b, c] = ct;
      return a * 1000ull + b + c;
    }
  }
  return 0;
}

}  // namespace libcudacxx_tuple_cases
