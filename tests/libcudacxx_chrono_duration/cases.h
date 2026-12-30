// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/chrono> duration construction, signed duration_cast, rational periods, and wrong-ratio controls.
#pragma once

#include <cuda/std/chrono>
#include <cuda/std/cstdint>
#include <cuda/std/ratio>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_CHRONO_HD __host__ __device__
#else
#define CUDA_EMU_CHRONO_HD
#endif

namespace chrono_dur_checks {

namespace ch = cuda::std::chrono;
using cuda::std::ratio;

using Sec64 = ch::duration<int64_t>;
using Ms64 = ch::duration<int64_t, ratio<1, 1000>>;
using Us64 = ch::duration<int64_t, ratio<1, 1000000>>;
using Ns64 = ch::duration<int64_t, ratio<1, 1000000000>>;
using Thirds32 = ch::duration<int32_t, ratio<1, 3>>;
using Sixths64 = ch::duration<int64_t, ratio<1, 6>>;
using TwoFifths64 = ch::duration<int64_t, ratio<2, 5>>;
using ThreeFourths64 = ch::duration<int64_t, ratio<3, 4>>;

// 1. Exact compile-time type & trait signatures:
static_assert(cuda::std::is_same_v<Sec64::rep, int64_t>);
static_assert(cuda::std::is_same_v<Sec64::period, ratio<1, 1>>);
static_assert(cuda::std::is_same_v<Ms64::period, ratio<1, 1000>>);
static_assert(cuda::std::is_convertible_v<Sec64, Ms64>);
static_assert(!cuda::std::is_convertible_v<Ms64, Sec64>);
static_assert(cuda::std::is_convertible_v<Thirds32, Sixths64>);
static_assert(!cuda::std::is_convertible_v<Sixths64, Thirds32>);
static_assert(cuda::std::is_same_v<
    cuda::std::common_type_t<ch::duration<int64_t, ratio<1, 3>>, ch::duration<int64_t, ratio<1, 2>>>,
    Sixths64>);
static_assert(cuda::std::is_same_v<decltype(ch::duration_cast<Sec64>(Ms64{1000})), Sec64>);
static_assert(cuda::std::is_same_v<decltype(ch::floor<Sec64>(Ms64{-1})), Sec64>);
static_assert(cuda::std::is_same_v<decltype(ch::ceil<Sec64>(Ms64{1})), Sec64>);
static_assert(cuda::std::is_same_v<decltype(ch::round<Sec64>(Ms64{1500})), Sec64>);
static_assert(cuda::std::is_same_v<decltype(ch::abs(Ms64{-5})), Ms64>);

// 2. Deliberately wrong ratio & lossy-conversion compile-time controls:
#ifdef CUDA_EMU_CHRONO_FAULT_ZERO_DENOM
using BadZeroDen = ch::duration<int64_t, ratio<1, 0>>;
inline int64_t use_bad_zero(BadZeroDen d) { return d.count(); }
#endif

#ifdef CUDA_EMU_CHRONO_FAULT_NEGATIVE_RATIO
using BadNegPeriod = ch::duration<int64_t, ratio<-1, 1000>>;
inline int64_t use_bad_neg(BadNegPeriod d) { return d.count(); }
#endif

#ifdef CUDA_EMU_CHRONO_FAULT_IMPLICIT_LOSSY
CUDA_EMU_CHRONO_HD inline Sec64 bad_implicit_lossy(Ms64 m) { return m; }
#endif

CUDA_EMU_CHRONO_HD inline uint64_t as_u64(int64_t v) noexcept {
  return static_cast<uint64_t>(v);
}

CUDA_EMU_CHRONO_HD inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: construction_and_limits (0..7)
    case 0: return as_u64(Sec64::zero().count());
    case 1: return as_u64(Ms64(Sec64(7)).count());
    case 2: return as_u64(Ms64(Sec64(-13)).count());
    case 3: return as_u64(Sixths64(Thirds32(-19)).count());
    case 4: return as_u64(ch::duration<int16_t>::min().count());
    case 5: return as_u64(ch::duration<int16_t>::max().count());
    case 6: return as_u64(Us64(ch::minutes(2)).count());
    case 7: return as_u64(ch::seconds(ch::hours(-3)).count());

    // Group 1: positive_and_negative_cast (8..15)
    case 8: {
#ifdef CUDA_EMU_CHRONO_FAULT_WRONG_RATIO
      using WrongMs = ch::duration<int64_t, ratio<1, 100>>;
      return as_u64(ch::duration_cast<Sec64>(WrongMs(2999)).count());
#else
      return as_u64(ch::duration_cast<Sec64>(Ms64(2999)).count());
#endif
    }
    case 9:  return as_u64(ch::duration_cast<Sec64>(Ms64(-2999)).count());
    case 10: return as_u64(ch::duration_cast<Sec64>(Ms64(-999)).count());
    case 11: return as_u64(ch::duration_cast<Sec64>(Ms64(999)).count());
    case 12: return as_u64(ch::duration_cast<Ms64>(Us64(-1001)).count());
    case 13: return as_u64(ch::duration_cast<Ms64>(Us64(1001)).count());
    case 14: return as_u64(ch::duration_cast<Us64>(Ns64(-1999)).count());
    case 15: return as_u64(ch::duration_cast<ch::minutes>(Sec64(-119)).count());

    // Group 2: rational_and_rounding (16..23)
    case 16: return as_u64(ch::duration_cast<ThreeFourths64>(TwoFifths64(15)).count());
    case 17: return as_u64(ch::duration_cast<ThreeFourths64>(TwoFifths64(-15)).count());
    case 18: return as_u64(ch::duration_cast<ThreeFourths64>(TwoFifths64(-14)).count());
    case 19: return as_u64(ch::floor<Sec64>(Ms64(-1)).count());
    case 20: return as_u64(ch::ceil<Sec64>(Ms64(1)).count());
    case 21: return as_u64(ch::round<Sec64>(Ms64(1500)).count());
    case 22: return as_u64(ch::round<Sec64>(Ms64(-2500)).count());
    case 23: return as_u64(ch::abs(Ms64(-42007)).count());

    // Group 3: mixed_period_arithmetic (24..31)
    case 24: return as_u64((Sec64(2) + Ms64(-250)).count());
    case 25: return as_u64((Sec64(-2) - Ms64(250)).count());
    case 26: return as_u64((ch::duration<int64_t, ratio<1, 3>>(1) + ch::duration<int64_t, ratio<1, 2>>(1)).count());
    case 27: return as_u64((ch::duration<int64_t, ratio<1, 3>>(-2) + ch::duration<int64_t, ratio<1, 2>>(1)).count());
    case 28: return as_u64((Ms64(-3500) % Sec64(1)).count());
    case 29: return as_u64(Ms64(-3500) / Sec64(1));
    case 30: return as_u64((-Ms64(-1234)).count());
    case 31: return (Sec64(-1) < Ms64(-999) ? 1ull : 0ull) +
                    (Sec64(1) == Ms64(1000) ? 2ull : 0ull) +
                    (Ms64(-1001) < Sec64(-1) ? 4ull : 0ull);
  }
  return 0;
}

}  // namespace chrono_dur_checks
