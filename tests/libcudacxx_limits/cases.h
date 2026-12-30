// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/limits> (cuda::std::numeric_limits) specialization & boundary-constant checks,
// wrong-constant controls, and 32 runtime cases (integer bounds, float/double IEEE-754 bits, cv/traits).
#pragma once

#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

namespace libcudacxx_limits_cases {

struct UserTag {};

template <typename T>
using NL = cuda::std::numeric_limits<T>;

// Compile-time specialization & member checks across bool, ints, float, double, cv, and UserTag:
static_assert(NL<bool>::is_specialized && !NL<bool>::is_signed && NL<bool>::is_integer && NL<bool>::digits == 1);
static_assert(NL<int8_t>::is_specialized && NL<int8_t>::is_signed && NL<int8_t>::digits == 7);
static_assert(NL<uint8_t>::is_specialized && !NL<uint8_t>::is_signed && NL<uint8_t>::digits == 8 && NL<uint8_t>::is_modulo);
static_assert(NL<int16_t>::digits == 15 && NL<uint16_t>::digits == 16);
static_assert(NL<int32_t>::digits == 31 && NL<uint32_t>::digits == 32);
static_assert(NL<int64_t>::digits == 63 && NL<uint64_t>::digits == 64);

static_assert(NL<float>::is_specialized && NL<float>::is_signed && !NL<float>::is_integer && NL<float>::is_iec559);
static_assert(NL<float>::digits == 24 && NL<float>::digits10 == 6 && NL<float>::max_digits10 == 9);
static_assert(NL<float>::min_exponent == -125 && NL<float>::max_exponent == 128 && NL<float>::radix == 2);
static_assert(NL<float>::has_infinity && NL<float>::has_quiet_NaN && NL<float>::has_signaling_NaN);
static_assert(NL<float>::round_style == cuda::std::round_to_nearest);

static_assert(NL<double>::is_specialized && NL<double>::is_signed && !NL<double>::is_integer && NL<double>::is_iec559);
static_assert(NL<double>::digits == 53 && NL<double>::digits10 == 15 && NL<double>::max_digits10 == 17);
static_assert(NL<double>::min_exponent == -1021 && NL<double>::max_exponent == 1024 && NL<double>::radix == 2);

static_assert(NL<const float>::is_specialized && NL<const float>::digits == 24);
static_assert(NL<volatile uint32_t>::is_specialized && NL<volatile uint32_t>::digits == 32);
static_assert(NL<const volatile int64_t>::is_specialized && NL<const volatile int64_t>::digits == 63);
static_assert(!NL<UserTag>::is_specialized && NL<UserTag>::digits == 0);

// Return types & noexcept signatures:
static_assert(cuda::std::is_same_v<decltype(NL<uint64_t>::max()), uint64_t> && noexcept(NL<uint64_t>::max()));
static_assert(cuda::std::is_same_v<decltype(NL<float>::infinity()), float> && noexcept(NL<float>::infinity()));
static_assert(cuda::std::is_same_v<decltype(NL<double>::denorm_min()), double> && noexcept(NL<double>::denorm_min()));
static_assert(cuda::std::is_same_v<decltype(NL<const float>::epsilon()), float> && noexcept(NL<const float>::epsilon()));

// Compile-time wrong-constant controls:
#ifdef CUDA_EMU_LIMITS_FAULT_FLOAT_DIGITS
static_assert(NL<float>::digits == 23, "float digits must be 24 (including implicit leading bit)");
#endif

#ifdef CUDA_EMU_LIMITS_FAULT_INT32_MAX
static_assert(NL<int32_t>::max() == 0x7FFFFFFE, "int32_t max must be 0x7FFFFFFF");
#endif

#ifdef CUDA_EMU_LIMITS_FAULT_USER_SPECIALIZED
static_assert(NL<UserTag>::is_specialized, "unspecialized user type must have is_specialized == false");
#endif

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: integer_bounds (0..7)
    case 0: return (NL<bool>::min() ? 1ull : 0ull) * 10ull + (NL<bool>::max() ? 1ull : 0ull);
    case 1: return static_cast<uint64_t>(static_cast<uint8_t>(NL<int8_t>::min())) * 1000ull +
                   static_cast<uint64_t>(static_cast<uint8_t>(NL<int8_t>::max()));
    case 2: return static_cast<uint64_t>(NL<uint8_t>::min()) * 1000ull + NL<uint8_t>::max();
    case 3: return static_cast<uint64_t>(static_cast<uint16_t>(NL<int16_t>::min())) * 100000ull +
                   static_cast<uint64_t>(static_cast<uint16_t>(NL<int16_t>::max()));
    case 4: return static_cast<uint64_t>(NL<uint16_t>::max()) * 1000ull + NL<uint16_t>::digits;
    case 5: return (static_cast<uint64_t>(static_cast<uint32_t>(NL<int32_t>::min())) << 32) |
                   static_cast<uint32_t>(NL<int32_t>::max());
    case 6: return (static_cast<uint64_t>(NL<uint32_t>::max()) << 8) | static_cast<uint64_t>(NL<uint32_t>::digits);
    case 7: return static_cast<uint64_t>(NL<int64_t>::min()) ^ static_cast<uint64_t>(NL<int64_t>::max()) ^
                   NL<uint64_t>::max();

    // Group 1: float_bits (8..15)
    case 8:  return cuda::std::bit_cast<uint32_t>(NL<float>::min());
    case 9:  return cuda::std::bit_cast<uint32_t>(NL<float>::lowest());
    case 10: return cuda::std::bit_cast<uint32_t>(NL<float>::max());
    case 11: return cuda::std::bit_cast<uint32_t>(NL<float>::epsilon());
    case 12: return cuda::std::bit_cast<uint32_t>(NL<float>::round_error());
    case 13: return cuda::std::bit_cast<uint32_t>(NL<float>::infinity());
    case 14: return cuda::std::bit_cast<uint32_t>(NL<float>::denorm_min());
    case 15: return static_cast<uint64_t>(NL<float>::digits) * 1000000ull +
                    static_cast<uint64_t>(NL<float>::max_digits10) * 10000ull +
                    static_cast<uint64_t>(NL<float>::max_exponent) * 10ull +
                    static_cast<uint64_t>(NL<float>::radix);

    // Group 2: double_bits (16..23)
    case 16: return cuda::std::bit_cast<uint64_t>(NL<double>::min());
    case 17: return cuda::std::bit_cast<uint64_t>(NL<double>::lowest());
    case 18: return cuda::std::bit_cast<uint64_t>(NL<double>::max());
    case 19: {
      uint64_t bits = cuda::std::bit_cast<uint64_t>(NL<double>::epsilon());
#ifdef CUDA_EMU_LIMITS_FAULT_WRONG_CONSTANT
      bits ^= 1ull;
#endif
      return bits;
    }
    case 20: return cuda::std::bit_cast<uint64_t>(NL<double>::round_error());
    case 21: return cuda::std::bit_cast<uint64_t>(NL<double>::infinity());
    case 22: return cuda::std::bit_cast<uint64_t>(NL<double>::denorm_min());
    case 23: return static_cast<uint64_t>(NL<double>::digits) * 1000000ull +
                    static_cast<uint64_t>(NL<double>::max_digits10) * 10000ull +
                    static_cast<uint64_t>(NL<double>::max_exponent);

    // Group 3: cv_and_traits (24..31)
    case 24: return cuda::std::bit_cast<uint32_t>(NL<const float>::max());
    case 25: return NL<volatile uint32_t>::max();
    case 26: return static_cast<uint64_t>(NL<const volatile int64_t>::max());
    case 27: return (NL<UserTag>::is_specialized ? 1ull : 0ull) + static_cast<uint64_t>(NL<UserTag>::digits) * 10ull;
    case 28: {
      const uint32_t q = cuda::std::bit_cast<uint32_t>(NL<float>::quiet_NaN());
      const uint32_t s = cuda::std::bit_cast<uint32_t>(NL<float>::signaling_NaN());
      const bool q_ok = ((q & 0x7F800000u) == 0x7F800000u) && ((q & 0x007FFFFFu) != 0u);
      const bool s_ok = ((s & 0x7F800000u) == 0x7F800000u) && ((s & 0x007FFFFFu) != 0u);
      return (q_ok ? 1ull : 0ull) + (s_ok ? 2ull : 0ull);
    }
    case 29: {
      const uint64_t q = cuda::std::bit_cast<uint64_t>(NL<double>::quiet_NaN());
      const uint64_t s = cuda::std::bit_cast<uint64_t>(NL<double>::signaling_NaN());
      const bool q_ok = ((q & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) && ((q & 0x000FFFFFFFFFFFFFull) != 0ull);
      const bool s_ok = ((s & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) && ((s & 0x000FFFFFFFFFFFFFull) != 0ull);
      return (q_ok ? 1ull : 0ull) + (s_ok ? 2ull : 0ull);
    }
    case 30: {
      uint64_t bits = 0;
      if (NL<float>::is_iec559) bits |= 1ull << 0;
      if (NL<double>::is_iec559) bits |= 1ull << 1;
      if (NL<float>::has_infinity && NL<double>::has_infinity) bits |= 1ull << 2;
      if (NL<float>::has_quiet_NaN && NL<double>::has_quiet_NaN) bits |= 1ull << 3;
      if (NL<float>::has_signaling_NaN && NL<double>::has_signaling_NaN) bits |= 1ull << 4;
      if (NL<float>::round_style == cuda::std::round_to_nearest) bits |= 1ull << 5;
      return bits;
    }
    case 31: return static_cast<uint64_t>(NL<int32_t>::lowest() == NL<int32_t>::min()) * 10ull +
                    static_cast<uint64_t>(NL<float>::lowest() < 0.0f && NL<float>::min() > 0.0f);
  }
  return 0;
}

}  // namespace libcudacxx_limits_cases
