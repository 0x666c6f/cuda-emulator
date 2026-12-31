// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/ratio> normalization (signed denominators, GCD, zero), SI prefixes, arithmetic, and wrong-ratio controls.
#pragma once

#include <cuda/std/cstdint>
#include <cuda/std/ratio>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_RATIO_HD __host__ __device__
#else
#define CUDA_EMU_RATIO_HD
#endif

namespace ratio_checks {

using cuda::std::ratio;
using cuda::std::ratio_add;
using cuda::std::ratio_subtract;
using cuda::std::ratio_multiply;
using cuda::std::ratio_divide;

// 1. Exact compile-time normalization, SI typedefs, arithmetic, and comparison signatures:
static_assert(cuda::std::is_same_v<ratio<6, 8>::type, ratio<3, 4>>);
static_assert(cuda::std::is_same_v<ratio<6, -8>::type, ratio<-3, 4>>);
static_assert(cuda::std::is_same_v<ratio<-6, -8>::type, ratio<3, 4>>);
static_assert(cuda::std::is_same_v<ratio<0, -42>::type, ratio<0, 1>>);
static_assert(cuda::std::is_same_v<ratio<1071, 462>::type, ratio<51, 22>>);

static_assert(cuda::std::is_same_v<cuda::std::nano, ratio<1, 1000000000>>);
static_assert(cuda::std::is_same_v<cuda::std::micro, ratio<1, 1000000>>);
static_assert(cuda::std::is_same_v<cuda::std::milli, ratio<1, 1000>>);
static_assert(cuda::std::is_same_v<cuda::std::kilo, ratio<1000, 1>>);
static_assert(cuda::std::is_same_v<cuda::std::mega, ratio<1000000, 1>>);
static_assert(cuda::std::is_same_v<cuda::std::giga, ratio<1000000000, 1>>);
static_assert(cuda::std::is_same_v<cuda::std::exa, ratio<1000000000000000000ll, 1>>);
static_assert(cuda::std::is_same_v<cuda::std::atto, ratio<1, 1000000000000000000ll>>);

static_assert(cuda::std::is_same_v<ratio_add<ratio<1, 3>, ratio<1, 6>>, ratio<1, 2>>);
static_assert(cuda::std::is_same_v<ratio_subtract<ratio<1, 4>, ratio<3, 4>>, ratio<-1, 2>>);
static_assert(cuda::std::is_same_v<ratio_multiply<ratio<-2, 3>, ratio<9, -4>>, ratio<3, 2>>);
static_assert(cuda::std::is_same_v<ratio_divide<ratio<3, 4>, ratio<-9, 8>>, ratio<-2, 3>>);

static_assert(cuda::std::ratio_equal_v<ratio<2, -4>, ratio<-1, 2>>);
static_assert(cuda::std::ratio_not_equal_v<ratio<2, -4>, ratio<1, 2>>);
static_assert(cuda::std::ratio_less_v<ratio<-2, 3>, ratio<-1, 2>>);
static_assert(cuda::std::ratio_less_equal_v<ratio<3, -6>, ratio<-1, 2>>);
static_assert(cuda::std::ratio_greater_v<ratio<1, 2>, ratio<1, 3>>);
static_assert(cuda::std::ratio_greater_equal_v<ratio<0, -5>, ratio<0, 9>>);

// 2. Deliberate wrong-ratio compile-time controls:
#ifdef CUDA_EMU_RATIO_FAULT_ZERO_DENOM
using BadZeroDen = ratio<1, 0>;
static_assert(BadZeroDen::den == 0);
#endif

#ifdef CUDA_EMU_RATIO_FAULT_DIVIDE_BY_ZERO
using BadDivZero = ratio_divide<ratio<1, 2>, ratio<0, 1>>;
static_assert(BadDivZero::num == 0);
#endif

#ifdef CUDA_EMU_RATIO_FAULT_WRONG_REDUCED_TYPE
static_assert(cuda::std::is_same_v<ratio<6, -8>::type, ratio<3, 4>>);
#endif

CUDA_EMU_RATIO_HD inline uint64_t as_u64(int64_t v) noexcept {
  return static_cast<uint64_t>(v);
}

CUDA_EMU_RATIO_HD inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: normalization_and_signs (0..7)
    case 0: return as_u64(ratio<6, 8>::num * 100 + ratio<6, 8>::den);
    case 1: return as_u64(ratio<6, -8>::den);
    case 2: {
#ifdef CUDA_EMU_RATIO_FAULT_WRONG_RATIO
      return as_u64(ratio<6, 8>::num);
#else
      return as_u64(ratio<6, -8>::num);
#endif
    }
    case 3: return as_u64(ratio<-6, -8>::num * 100 + ratio<-6, -8>::den);
    case 4: return as_u64(ratio<0, -42>::num * 100 + ratio<0, -42>::den);
    case 5: return as_u64(ratio<1071, 462>::num * 100 + ratio<1071, 462>::den);
    case 6: return as_u64(ratio<-1071, 462>::num);
    case 7: return as_u64(ratio<7, -1>::num * 100 + ratio<7, -1>::den);

    // Group 1: si_prefix_constants (8..15)
    case 8:  return as_u64(cuda::std::atto::den);
    case 9:  return as_u64(cuda::std::femto::den);
    case 10: return as_u64(cuda::std::pico::den);
    case 11: return as_u64(cuda::std::nano::den);
    case 12: return as_u64(cuda::std::micro::den * 1000 + cuda::std::milli::den);
    case 13: return as_u64(cuda::std::centi::den * 100 + cuda::std::deci::den);
    case 14: return as_u64(cuda::std::deca::num * 10000 + cuda::std::hecto::num * 10 + cuda::std::kilo::num);
    case 15: return as_u64(cuda::std::exa::num);

    // Group 2: ratio_arithmetic (16..23)
    case 16: {
      using R = ratio_add<ratio<1, 3>, ratio<1, 6>>;
      return as_u64(R::num * 100 + R::den);
    }
    case 17: {
      using R = ratio_add<ratio<-5, 6>, ratio<1, -3>>;
      return as_u64(R::num);
    }
    case 18: {
      using R = ratio_subtract<ratio<1, 4>, ratio<3, 4>>;
      return as_u64(R::num * 100 - R::den);
    }
    case 19: {
      using R = ratio_multiply<ratio<-2, 3>, ratio<9, -4>>;
      return as_u64(R::num * 100 + R::den);
    }
    case 20: {
      using R = ratio_divide<ratio<3, 4>, ratio<-9, 8>>;
      return as_u64(R::num);
    }
    case 21: {
      using R = ratio_divide<ratio<3, 4>, ratio<-9, 8>>;
      return as_u64(R::den);
    }
    case 22: {
      using R = ratio_multiply<cuda::std::giga, cuda::std::nano>;
      return as_u64(R::num * 100 + R::den);
    }
    case 23: {
      using R = ratio_multiply<ratio<1000000000ll, 7>, ratio<14, 1000000000ll>>;
      return as_u64(R::num * 100 + R::den);
    }

    // Group 3: ratio_comparisons (24..31)
    case 24: return (cuda::std::ratio_equal_v<ratio<2, -4>, ratio<-1, 2>> ? 1ull : 0ull) +
                    (cuda::std::ratio_equal_v<ratio<-3, -6>, ratio<1, 2>> ? 2ull : 0ull) +
                    (cuda::std::ratio_equal_v<ratio<0, -9>, ratio<0, 5>> ? 4ull : 0ull);
    case 25: return (cuda::std::ratio_not_equal_v<ratio<2, -4>, ratio<1, 2>> ? 1ull : 0ull) +
                    (cuda::std::ratio_not_equal_v<ratio<1, 3>, ratio<1, 2>> ? 2ull : 0ull) +
                    (!cuda::std::ratio_not_equal_v<ratio<4, 6>, ratio<2, 3>> ? 4ull : 0ull);
    case 26: return (cuda::std::ratio_less_v<ratio<-2, 3>, ratio<-1, 2>> ? 1ull : 0ull) +
                    (cuda::std::ratio_less_v<ratio<1, -3>, ratio<0, 1>> ? 2ull : 0ull) +
                    (!cuda::std::ratio_less_v<ratio<1, 2>, ratio<1, 3>> ? 4ull : 0ull);
    case 27: return (cuda::std::ratio_less_equal_v<ratio<3, -6>, ratio<-1, 2>> ? 1ull : 0ull) +
                    (cuda::std::ratio_less_equal_v<ratio<-5, 6>, ratio<-2, 3>> ? 2ull : 0ull) +
                    (!cuda::std::ratio_less_equal_v<ratio<1, 2>, ratio<1, 3>> ? 4ull : 0ull);
    case 28: return (cuda::std::ratio_greater_v<ratio<1, 2>, ratio<1, 3>> ? 1ull : 0ull) +
                    (cuda::std::ratio_greater_v<ratio<-1, 3>, ratio<-1, 2>> ? 2ull : 0ull) +
                    (!cuda::std::ratio_greater_v<ratio<-1, 2>, ratio<-1, 3>> ? 4ull : 0ull);
    case 29: return (cuda::std::ratio_greater_equal_v<ratio<0, -5>, ratio<0, 9>> ? 1ull : 0ull) +
                    (cuda::std::ratio_greater_equal_v<cuda::std::mega, cuda::std::kilo> ? 2ull : 0ull) +
                    (!cuda::std::ratio_greater_equal_v<cuda::std::micro, cuda::std::milli> ? 4ull : 0ull);
    case 30: {
      using R = ratio_add<ratio<0, -7>, ratio<-4, -6>>;
      return as_u64(R::num * 100 + R::den);
    }
    case 31: {
      using R = ratio_divide<cuda::std::tera, cuda::std::giga>;
      return as_u64(R::num * 100 + R::den);
    }
  }
  return 0;
}

}  // namespace ratio_checks
