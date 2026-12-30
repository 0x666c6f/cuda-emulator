// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/bit> C++20 constant-evaluated (consteval/constexpr) cuda::std::bit_cast
// of trivially copyable fixed arrays with representative signed-zero words.
#pragma once

#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace bit_cast_constexpr_array_checks {

static_assert(__cplusplus >= 202002L, "requires C++20");

struct FixedF32x2 {
  float v[2];
};
static_assert(sizeof(FixedF32x2) == 8 && cuda::std::is_trivially_copyable_v<FixedF32x2>);

struct FixedF64x2 {
  double v[2];
};
static_assert(sizeof(FixedF64x2) == 16 && cuda::std::is_trivially_copyable_v<FixedF64x2>);

consteval uint64_t mix_pair(cuda::std::array<uint64_t, 2> a) noexcept { return a[0] ^ (a[1] >> 1); }

consteval uint64_t eval_constexpr_case(int idx) noexcept {
  switch (idx) {
    // Group 0: constexpr_f32_signed_zero_arrays (0..7)
    case 0: {
#ifdef CUDA_EMU_BCCE_FAULT_SIGN_FLIP
      // Deliberate control: flip -0.0f to +0.0f in the consteval table.
      return cuda::std::bit_cast<uint64_t>(cuda::std::array<float, 2>{+0.0f, +0.0f});
#else
      return cuda::std::bit_cast<uint64_t>(cuda::std::array<float, 2>{-0.0f, +0.0f});
#endif
    }
    case 1: return cuda::std::bit_cast<uint64_t>(cuda::std::array<float, 2>{+0.0f, -0.0f});
    case 2: return cuda::std::bit_cast<uint64_t>(cuda::std::array<float, 2>{-0.0f, -0.0f});
    case 3: return cuda::std::bit_cast<uint64_t>(cuda::std::array<float, 2>{+0.0f, +0.0f});
    case 4: {
      auto fa = cuda::std::bit_cast<cuda::std::array<float, 2>>(0x8000000000000000ull);
      auto ua = cuda::std::bit_cast<cuda::std::array<uint32_t, 2>>(fa);
      return cuda::std::bit_cast<uint64_t>(ua);
    }
    case 5: {
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(cuda::std::array<float, 2>{-0.0f, +0.0f});
      auto fa = cuda::std::bit_cast<cuda::std::array<float, 2>>(b);
      return cuda::std::bit_cast<uint64_t>(fa);
    }
    case 6: {
      auto b = cuda::std::bit_cast<cuda::std::array<cuda::std::byte, 8>>(cuda::std::array<float, 2>{-0.0f, -0.0f});
      return cuda::std::bit_cast<uint64_t>(b);
    }
    case 7: {
      auto a = cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(
          cuda::std::array<float, 4>{-0.0f, +0.0f, -0.0f, +0.0f});
      return mix_pair(a);
    }

    // Group 1: constexpr_f64_signed_zero_arrays (8..15)
    case 8:  return cuda::std::bit_cast<cuda::std::array<uint64_t, 1>>(cuda::std::array<double, 1>{-0.0})[0];
    case 9:  return cuda::std::bit_cast<cuda::std::array<uint64_t, 1>>(cuda::std::array<double, 1>{+0.0})[0];
    case 10: return mix_pair(cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(cuda::std::array<double, 2>{-0.0, +0.0}));
    case 11: return mix_pair(cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(cuda::std::array<double, 2>{+0.0, -0.0}));
    case 12: return mix_pair(cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(cuda::std::array<double, 2>{-0.0, -0.0}));
    case 13: {
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 16>>(cuda::std::array<double, 2>{-0.0, -0.0});
      auto da = cuda::std::bit_cast<cuda::std::array<double, 2>>(b);
      return mix_pair(cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(da));
    }
    case 14: {
      auto u32 = cuda::std::bit_cast<cuda::std::array<uint32_t, 2>>(cuda::std::array<double, 1>{-0.0});
      return cuda::std::bit_cast<uint64_t>(u32);
    }
    case 15: {
      auto b = cuda::std::bit_cast<cuda::std::array<cuda::std::byte, 8>>(cuda::std::array<double, 1>{-0.0});
      return cuda::std::bit_cast<uint64_t>(b);
    }

    // Group 2: constexpr_signed_zero_and_specials_arrays (16..23)
    case 16:
      return cuda::std::bit_cast<uint64_t>(
          cuda::std::array<float, 2>{-0.0f, cuda::std::bit_cast<float>(0x7FC00001u)});
    case 17:
      return cuda::std::bit_cast<uint64_t>(
          cuda::std::array<float, 2>{cuda::std::bit_cast<float>(0xFFC0BEEFu), -0.0f});
    case 18:
      return cuda::std::bit_cast<uint64_t>(
          cuda::std::array<float, 2>{-0.0f, cuda::std::bit_cast<float>(0x80000001u)});
    case 19:
      return cuda::std::bit_cast<uint64_t>(
          cuda::std::array<float, 2>{cuda::std::bit_cast<float>(0x7F800000u), -0.0f});
    case 20:
      return cuda::std::bit_cast<uint64_t>(
          cuda::std::array<float, 2>{-0.0f, cuda::std::bit_cast<float>(0xFF800000u)});
    case 21:
      return mix_pair(cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(
          cuda::std::array<double, 2>{-0.0, cuda::std::bit_cast<double>(0xFFF8000000123456ull)}));
    case 22:
      return mix_pair(cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(
          cuda::std::array<double, 2>{cuda::std::bit_cast<double>(0x8000000000000001ull), -0.0}));
    case 23: {
      auto i32 = cuda::std::bit_cast<cuda::std::array<int32_t, 2>>(cuda::std::array<float, 2>{-0.0f, -1.0f});
      return cuda::std::bit_cast<uint64_t>(i32);
    }

    // Group 3: constexpr_fixed_array_aggregates_and_chains (24..31)
    case 24: return cuda::std::bit_cast<uint64_t>(FixedF32x2{{-0.0f, +0.0f}});
    case 25: {
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(FixedF32x2{{+0.0f, -0.0f}});
      auto s = cuda::std::bit_cast<FixedF32x2>(b);
      return cuda::std::bit_cast<uint64_t>(s);
    }
    case 26: return mix_pair(cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(FixedF64x2{{-0.0, -0.0}}));
    case 27: {
      cuda::std::array<cuda::std::array<float, 1>, 2> nested = {{{-0.0f}, {+0.0f}}};
      return cuda::std::bit_cast<uint64_t>(nested);
    }
    case 28: {
      auto m = cuda::std::bit_cast<cuda::std::array<cuda::std::array<uint8_t, 4>, 2>>(
          cuda::std::array<float, 2>{-0.0f, -0.0f});
      return cuda::std::bit_cast<uint64_t>(m);
    }
    case 29: {
      auto u16 = cuda::std::bit_cast<cuda::std::array<uint16_t, 4>>(cuda::std::array<float, 2>{-0.0f, +0.0f});
      return cuda::std::bit_cast<uint64_t>(u16);
    }
    case 30: {
      auto s = cuda::std::bit_cast<FixedF32x2>(0x8000000080000000ull);
      auto fa = cuda::std::bit_cast<cuda::std::array<float, 2>>(s);
      return cuda::std::bit_cast<uint64_t>(fa);
    }
    case 31: {
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(cuda::std::array<float, 2>{-0.0f, +0.0f});
      auto s = cuda::std::bit_cast<FixedF32x2>(b);
      auto u32 = cuda::std::bit_cast<cuda::std::array<uint32_t, 2>>(s);
      return cuda::std::bit_cast<uint64_t>(u32);
    }
  }
  return 0;
}

consteval cuda::std::array<uint64_t, 32> build_constexpr_table() noexcept {
  cuda::std::array<uint64_t, 32> t{};
  for (int i = 0; i < 32; ++i) t[i] = eval_constexpr_case(i);
  return t;
}

inline constexpr cuda::std::array<uint64_t, 32> CONSTEXPR_TABLE = build_constexpr_table();

template <uint64_t V>
struct ConstTag {
  static constexpr uint64_t value = V;
};
#ifndef CUDA_EMU_BCCE_FAULT_SIGN_FLIP
static_assert(ConstTag<CONSTEXPR_TABLE[0]>::value == 0x0000000080000000ull);
#endif
static_assert(ConstTag<CONSTEXPR_TABLE[1]>::value == 0x8000000000000000ull);
static_assert(ConstTag<CONSTEXPR_TABLE[2]>::value == 0x8000000080000000ull);
static_assert(ConstTag<CONSTEXPR_TABLE[8]>::value == 0x8000000000000000ull);
static_assert(ConstTag<CONSTEXPR_TABLE[16]>::value == 0x7FC0000180000000ull);
static_assert(ConstTag<CONSTEXPR_TABLE[24]>::value == 0x0000000080000000ull);
static_assert(ConstTag<CONSTEXPR_TABLE[31]>::value == 0x0000000080000000ull);

#ifdef CUDA_EMU_BCCE_FAULT_WRONG_SIZE_F32_ARR
inline constexpr auto bad_wrong_size_f32_arr =
    cuda::std::bit_cast<cuda::std::array<uint8_t, 7>>(cuda::std::array<float, 2>{-0.0f, +0.0f});
#endif

#ifdef CUDA_EMU_BCCE_FAULT_WRONG_SIZE_F64_ARR
inline constexpr auto bad_wrong_size_f64_arr =
    cuda::std::bit_cast<cuda::std::array<uint32_t, 3>>(cuda::std::array<double, 2>{-0.0, +0.0});
#endif

#ifdef CUDA_EMU_BCCE_FAULT_NON_TRIVIAL
struct NonTrivialCE {
  float a, b;
  constexpr NonTrivialCE(float x, float y) : a(x), b(y) {}
  constexpr NonTrivialCE(const NonTrivialCE& o) : a(o.a), b(o.b) {}
};
static_assert(sizeof(NonTrivialCE) == 8);
inline constexpr auto bad_non_trivial_ce =
    cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(NonTrivialCE{-0.0f, +0.0f});
#endif

}  // namespace bit_cast_constexpr_array_checks
