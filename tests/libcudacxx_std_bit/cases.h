// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/bit> integer bit-operation signature checks, wrong-signature controls,
// and 32 zero/width-boundary runtime cases (countl/countr/popcount, has_single_bit/bit_width/
// bit_floor/bit_ceil, rotl/rotr, byteswap/endian), plus wrong-operation control.
#pragma once

#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace libcudacxx_std_bit_cases {

// Exact CUDA 13.5 noexcept signatures across unsigned integer widths:
static_assert(cuda::std::is_same_v<decltype(cuda::std::countl_zero(uint8_t{})), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::countl_zero(uint64_t{})), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::countl_one(uint32_t{})), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::countr_zero(uint16_t{})), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::countr_one(uint64_t{})), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::popcount(uint32_t{})), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::has_single_bit(uint64_t{})), bool>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_width(uint32_t{})), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_floor(uint64_t{})), uint64_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_ceil(uint32_t{})), uint32_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::rotl(uint32_t{}, 0)), uint32_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::rotr(uint64_t{}, 0)), uint64_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::byteswap(uint64_t{})), uint64_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::byteswap(int32_t{})), int32_t>);

static_assert(noexcept(cuda::std::countl_zero(uint32_t{})));
static_assert(noexcept(cuda::std::countl_one(uint32_t{})));
static_assert(noexcept(cuda::std::countr_zero(uint32_t{})));
static_assert(noexcept(cuda::std::countr_one(uint32_t{})));
static_assert(noexcept(cuda::std::popcount(uint32_t{})));
static_assert(noexcept(cuda::std::has_single_bit(uint32_t{})));
static_assert(noexcept(cuda::std::bit_width(uint32_t{})));
static_assert(noexcept(cuda::std::bit_floor(uint32_t{})));
static_assert(noexcept(cuda::std::bit_ceil(uint32_t{})));
static_assert(noexcept(cuda::std::rotl(uint32_t{}, 1)));
static_assert(noexcept(cuda::std::rotr(uint32_t{}, 1)));
static_assert(noexcept(cuda::std::byteswap(uint32_t{})));

// Compile-time wrong-signature controls:
#ifdef CUDA_EMU_STD_BIT_FAULT_SIGNED_POPCOUNT
inline int bad_signed_popcount(int32_t x) { return cuda::std::popcount(x); }
#endif

#ifdef CUDA_EMU_STD_BIT_FAULT_WRONG_RET_BIT_WIDTH
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_width(uint32_t{})), uint32_t>,
              "bit_width must return int, not T");
#endif

#ifdef CUDA_EMU_STD_BIT_FAULT_NON_NOEXCEPT_ROTL
static_assert(cuda::std::is_same_v<decltype(&cuda::std::rotl<uint32_t>), uint32_t (*)(uint32_t, int)>,
              "rotl must be noexcept");
#endif

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: count_and_popcount (0..7)
    case 0: return static_cast<uint64_t>(cuda::std::countl_zero(uint8_t{0})) * 1000000ull +
                   static_cast<uint64_t>(cuda::std::countl_zero(uint16_t{0})) * 10000ull +
                   static_cast<uint64_t>(cuda::std::countl_zero(uint32_t{0})) * 100ull +
                   static_cast<uint64_t>(cuda::std::countl_zero(uint64_t{0}));
    case 1: return static_cast<uint64_t>(cuda::std::countr_zero(uint8_t{0})) * 1000000ull +
                   static_cast<uint64_t>(cuda::std::countr_zero(uint16_t{0})) * 10000ull +
                   static_cast<uint64_t>(cuda::std::countr_zero(uint32_t{0})) * 100ull +
                   static_cast<uint64_t>(cuda::std::countr_zero(uint64_t{0}));
    case 2: return static_cast<uint64_t>(cuda::std::countl_one(uint8_t{0xFFu})) * 1000000ull +
                   static_cast<uint64_t>(cuda::std::countl_one(uint16_t{0xFFFFu})) * 10000ull +
                   static_cast<uint64_t>(cuda::std::countl_one(uint32_t{0xFFFFFFFFu})) * 100ull +
                   static_cast<uint64_t>(cuda::std::countl_one(uint64_t{0xFFFFFFFFFFFFFFFFull}));
    case 3: return static_cast<uint64_t>(cuda::std::countr_one(uint8_t{0xFFu})) * 1000000ull +
                   static_cast<uint64_t>(cuda::std::countr_one(uint16_t{0xFFFFu})) * 10000ull +
                   static_cast<uint64_t>(cuda::std::countr_one(uint32_t{0xFFFFFFFFu})) * 100ull +
                   static_cast<uint64_t>(cuda::std::countr_one(uint64_t{0xFFFFFFFFFFFFFFFFull}));
    case 4: return static_cast<uint64_t>(cuda::std::countl_zero(uint64_t{1})) * 10000ull +
                   static_cast<uint64_t>(cuda::std::countl_zero(uint64_t{1ull << 63})) * 100ull +
                   static_cast<uint64_t>(cuda::std::countr_zero(uint64_t{1ull << 63}));
    case 5: return static_cast<uint64_t>(cuda::std::countl_one(uint32_t{0xF0000000u})) * 1000ull +
                   static_cast<uint64_t>(cuda::std::countr_one(uint32_t{0x0000001Fu})) * 10ull +
                   static_cast<uint64_t>(cuda::std::countl_one(uint32_t{0}));
    case 6: return static_cast<uint64_t>(cuda::std::popcount(uint8_t{0})) * 1000000ull +
                   static_cast<uint64_t>(cuda::std::popcount(uint8_t{0xFFu})) * 10000ull +
                   static_cast<uint64_t>(cuda::std::popcount(uint32_t{0x55555555u})) * 100ull +
                   static_cast<uint64_t>(cuda::std::popcount(uint64_t{0xFFFFFFFFFFFFFFFFull}));
    case 7: return static_cast<uint64_t>(cuda::std::popcount(uint64_t{0x8000000000000001ull})) * 100ull +
                   static_cast<uint64_t>(cuda::std::popcount(uint16_t{0xAAAAu}));

    // Group 1: power_of_two_and_width (8..15)
    case 8: {
      uint64_t bits = 0;
      if (!cuda::std::has_single_bit(uint32_t{0})) bits |= 1ull << 0;
      if (cuda::std::has_single_bit(uint8_t{1})) bits |= 1ull << 1;
      if (cuda::std::has_single_bit(uint8_t{0x80u})) bits |= 1ull << 2;
      if (!cuda::std::has_single_bit(uint16_t{3})) bits |= 1ull << 3;
      if (cuda::std::has_single_bit(uint64_t{1ull << 63})) bits |= 1ull << 4;
      if (!cuda::std::has_single_bit(uint64_t{0xFFFFFFFFFFFFFFFFull})) bits |= 1ull << 5;
      return bits;
    }
    case 9: return static_cast<uint64_t>(cuda::std::bit_width(uint8_t{0})) * 1000000ull +
                   static_cast<uint64_t>(cuda::std::bit_width(uint8_t{0x80u})) * 10000ull +
                   static_cast<uint64_t>(cuda::std::bit_width(uint32_t{0xFFFFFFFFu})) * 100ull +
                   static_cast<uint64_t>(cuda::std::bit_width(uint64_t{1ull << 63}));
    case 10: return static_cast<uint64_t>(cuda::std::bit_floor(uint32_t{0})) * 10000ull +
                    static_cast<uint64_t>(cuda::std::bit_floor(uint32_t{1})) * 100ull +
                    static_cast<uint64_t>(cuda::std::bit_floor(uint8_t{0xFFu}));
    case 11: return cuda::std::bit_floor(uint64_t{0xFFFFFFFFFFFFFFFFull});
    case 12: return static_cast<uint64_t>(cuda::std::bit_ceil(uint32_t{0})) * 10000ull +
                    static_cast<uint64_t>(cuda::std::bit_ceil(uint32_t{1})) * 1000ull +
                    static_cast<uint64_t>(cuda::std::bit_ceil(uint32_t{5})) * 100ull +
                    static_cast<uint64_t>(cuda::std::bit_ceil(uint8_t{0x41u}));
    case 13: return cuda::std::bit_ceil(uint64_t{(1ull << 62) + 1ull});
    case 14: return cuda::std::bit_ceil(uint32_t{0x80000000u});
    case 15: return static_cast<uint64_t>(cuda::std::bit_width(uint16_t{0x0001u})) * 1000ull +
                    static_cast<uint64_t>(cuda::std::bit_width(uint16_t{0xFFFFu})) * 10ull +
                    static_cast<uint64_t>(cuda::std::bit_floor(uint16_t{0x0003u}));

    // Group 2: rotate (16..23)
    case 16:
#ifdef CUDA_EMU_STD_BIT_FAULT_WRONG_OP
      return cuda::std::rotr(uint32_t{0x12345678u}, 4);
#else
      return cuda::std::rotl(uint32_t{0x12345678u}, 4);
#endif
    case 17: return cuda::std::rotr(uint32_t{0x12345678u}, 4);
    case 18: return cuda::std::rotl(uint32_t{0x80000001u}, 0) ^ cuda::std::rotl(uint32_t{0x80000001u}, 32) ^
                    cuda::std::rotr(uint32_t{0x80000001u}, -32);
    case 19: return cuda::std::rotl(uint32_t{0x80000001u}, -1);
    case 20: return cuda::std::rotr(uint32_t{0x80000001u}, -1);
    case 21: return cuda::std::rotl(uint64_t{0x0123456789abcdefull}, 68);
    case 22: return cuda::std::rotr(uint64_t{0x0123456789abcdefull}, -68);
    case 23: return static_cast<uint64_t>(cuda::std::rotl(uint8_t{0x81u}, 1)) * 1000ull +
                    static_cast<uint64_t>(cuda::std::rotr(uint16_t{0x8001u}, 1));

    // Group 3: byteswap_and_endian (24..31)
    case 24: return cuda::std::byteswap(uint8_t{0xABu});
    case 25: return cuda::std::byteswap(uint16_t{0x1234u});
    case 26: return cuda::std::byteswap(uint32_t{0x12345678u});
    case 27: return cuda::std::byteswap(uint64_t{0x0123456789abcdefull});
    case 28: return cuda::std::byteswap(uint64_t{0}) +
                    (cuda::std::byteswap(uint64_t{0xFFFFFFFFFFFFFFFFull}) == 0xFFFFFFFFFFFFFFFFull ? 1ull : 0ull);
    case 29: return static_cast<uint64_t>(static_cast<uint16_t>(cuda::std::byteswap(static_cast<int16_t>(0x0180))));
    case 30: return static_cast<uint64_t>(static_cast<uint32_t>(cuda::std::byteswap(static_cast<int32_t>(0x12345678))));
    case 31: return (cuda::std::endian::native == cuda::std::endian::little) ? 1ull : 2ull;
  }
  return 0;
}

}  // namespace libcudacxx_std_bit_cases
