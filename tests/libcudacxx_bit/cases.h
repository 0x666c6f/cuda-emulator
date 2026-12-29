// SPDX-License-Identifier: Apache-2.0
// Shared CUDA 13.5 <cuda/bit> signature checks, wrong-signature controls, and 64 boundary cases
// for cuda::bit_reverse, cuda::bitfield_extract, cuda::bitfield_insert, and cuda::bitmask.
#pragma once

#include <cuda/bit>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace libcudacxx_bit_cases {

// 17 exact CUDA 13.5 noexcept signatures across uint8_t, uint16_t, uint32_t, uint64_t:
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bit_reverse<uint8_t>), uint8_t (*)(uint8_t) noexcept>,
    "cuda::bit_reverse<uint8_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bit_reverse<uint16_t>), uint16_t (*)(uint16_t) noexcept>,
    "cuda::bit_reverse<uint16_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bit_reverse<uint32_t>), uint32_t (*)(uint32_t) noexcept>,
    "cuda::bit_reverse<uint32_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bit_reverse<uint64_t>), uint64_t (*)(uint64_t) noexcept>,
    "cuda::bit_reverse<uint64_t> signature mismatch");

static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_extract<uint8_t>), uint8_t (*)(uint8_t, int, int) noexcept>,
    "cuda::bitfield_extract<uint8_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_extract<uint16_t>), uint16_t (*)(uint16_t, int, int) noexcept>,
    "cuda::bitfield_extract<uint16_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_extract<uint32_t>), uint32_t (*)(uint32_t, int, int) noexcept>,
    "cuda::bitfield_extract<uint32_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_extract<uint64_t>), uint64_t (*)(uint64_t, int, int) noexcept>,
    "cuda::bitfield_extract<uint64_t> signature mismatch");

static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_insert<uint8_t>), uint8_t (*)(uint8_t, uint8_t, int, int) noexcept>,
    "cuda::bitfield_insert<uint8_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_insert<uint16_t>), uint16_t (*)(uint16_t, uint16_t, int, int) noexcept>,
    "cuda::bitfield_insert<uint16_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_insert<uint32_t>), uint32_t (*)(uint32_t, uint32_t, int, int) noexcept>,
    "cuda::bitfield_insert<uint32_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitfield_insert<uint64_t>), uint64_t (*)(uint64_t, uint64_t, int, int) noexcept>,
    "cuda::bitfield_insert<uint64_t> signature mismatch");

static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitmask<>), uint32_t (*)(int, int) noexcept>,
    "cuda::bitmask<> default signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitmask<uint8_t>), uint8_t (*)(int, int) noexcept>,
    "cuda::bitmask<uint8_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitmask<uint16_t>), uint16_t (*)(int, int) noexcept>,
    "cuda::bitmask<uint16_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitmask<uint32_t>), uint32_t (*)(int, int) noexcept>,
    "cuda::bitmask<uint32_t> signature mismatch");
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bitmask<uint64_t>), uint64_t (*)(int, int) noexcept>,
    "cuda::bitmask<uint64_t> signature mismatch");

// Compile-time incorrect-signature controls:
#ifdef CUDA_EMU_BIT_FAULT_WRONG_SIG_NOEXCEPT
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bit_reverse<uint32_t>), uint32_t (*)(uint32_t)>,
    "incorrect non-noexcept signature must be rejected");
#endif

#ifdef CUDA_EMU_BIT_FAULT_WRONG_SIG_RET
static_assert(
    cuda::std::is_same_v<decltype(&cuda::bit_reverse<uint32_t>), uint64_t (*)(uint32_t) noexcept>,
    "incorrect return-type signature must be rejected");
#endif

#ifdef CUDA_EMU_BIT_FAULT_WRONG_SIG_SIGNED
inline int32_t bad_signed(int32_t x) { return cuda::bitfield_extract<int32_t>(x, 0, 4); }
#endif

constexpr int kTotalWords = 64;

#ifdef __CUDACC__
__device__
#endif
inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: bit_reverse (0..15)
    case 0:  return cuda::bit_reverse(uint8_t{0x00u});
    case 1:  return cuda::bit_reverse(uint8_t{0x01u});
    case 2:  return cuda::bit_reverse(uint8_t{0x80u});
    case 3:  return cuda::bit_reverse(uint8_t{0xA5u});
    case 4:  return cuda::bit_reverse(uint16_t{0x0000u});
    case 5:  return cuda::bit_reverse(uint16_t{0x0001u});
    case 6:  return cuda::bit_reverse(uint16_t{0x8000u});
    case 7:  return cuda::bit_reverse(uint16_t{0x1234u});
    case 8:  return cuda::bit_reverse(uint32_t{0x00000000u});
    case 9:  return cuda::bit_reverse(uint32_t{0x00000001u});
    case 10: return cuda::bit_reverse(uint32_t{0x80000000u});
    case 11: return cuda::bit_reverse(uint32_t{0x12345678u});
    case 12: return cuda::bit_reverse(uint64_t{0x0000000000000000ull});
    case 13: return cuda::bit_reverse(uint64_t{0x0000000000000001ull});
    case 14: return cuda::bit_reverse(uint64_t{0x8000000000000001ull});
    case 15: return cuda::bit_reverse(uint64_t{0x0123456789abcdefull});

    // Group 1: bitfield_extract (16..31)
    case 16: return cuda::bitfield_extract(uint8_t{0xFFu}, 0, 0);
    case 17: return cuda::bitfield_extract(uint8_t{0xFFu}, 8, 0);
    case 18: return cuda::bitfield_extract(uint8_t{0xA5u}, 0, 8);
    case 19: return cuda::bitfield_extract(uint8_t{0xA5u}, 7, 1);
    case 20: return cuda::bitfield_extract(uint16_t{0xCAFEu}, 4, 8);
    case 21: return cuda::bitfield_extract(uint16_t{0x8001u}, 15, 1);
    case 22: return cuda::bitfield_extract(uint16_t{0xCAFEu}, 16, 0);
    case 23: return cuda::bitfield_extract(uint32_t{0xDEADBEEFu}, 0, 0);
    case 24: return cuda::bitfield_extract(uint32_t{0xDEADBEEFu}, 32, 0);
    case 25: return cuda::bitfield_extract(uint32_t{0xDEADBEEFu}, 0, 32);
    case 26: return cuda::bitfield_extract(uint32_t{0xDEADBEEFu}, 31, 1);
    case 27: return cuda::bitfield_extract(uint32_t{0xDEADBEEFu}, 8, 12);
    case 28: return cuda::bitfield_extract(uint64_t{0xFEDCBA9876543210ull}, 0, 0);
    case 29: return cuda::bitfield_extract(uint64_t{0xFEDCBA9876543210ull}, 64, 0);
    case 30: return cuda::bitfield_extract(uint64_t{0xFEDCBA9876543210ull}, 0, 64);
    case 31: return cuda::bitfield_extract(uint64_t{0xFEDCBA9876543210ull}, 52, 12);

    // Group 2: bitfield_insert (32..47)
    case 32: return cuda::bitfield_insert(uint8_t{0xA5u}, uint8_t{0xFFu}, 0, 0);
    case 33: return cuda::bitfield_insert(uint8_t{0xA5u}, uint8_t{0xFFu}, 8, 0);
    case 34: return cuda::bitfield_insert(uint8_t{0xA5u}, uint8_t{0x3Cu}, 0, 8);
    case 35: return cuda::bitfield_insert(uint8_t{0x00u}, uint8_t{0xFFu}, 7, 1);
    case 36: return cuda::bitfield_insert(uint16_t{0xFFFFu}, uint16_t{0x0000u}, 4, 8);
    case 37: return cuda::bitfield_insert(uint16_t{0x1234u}, uint16_t{0xABCDu}, 16, 0);
    case 38: return cuda::bitfield_insert(uint16_t{0x0000u}, uint16_t{0xFFFFu}, 15, 1);
    case 39: return cuda::bitfield_insert(uint32_t{0xDEADBEEFu}, uint32_t{0x12345678u}, 0, 0);
    case 40: return cuda::bitfield_insert(uint32_t{0xDEADBEEFu}, uint32_t{0x12345678u}, 32, 0);
    case 41: return cuda::bitfield_insert(uint32_t{0xDEADBEEFu}, uint32_t{0x12345678u}, 0, 32);
    case 42: return cuda::bitfield_insert(uint32_t{0x00000000u}, uint32_t{0xFFFFFFFFu}, 31, 1);
    case 43: return cuda::bitfield_insert(uint32_t{0xFFFFFFFFu}, uint32_t{0x0000005Au}, 8, 8);
    case 44: return cuda::bitfield_insert(uint64_t{0x0123456789abcdefull}, uint64_t{0xdeadbeefull}, 64, 0);
    case 45: return cuda::bitfield_insert(uint64_t{0x0123456789abcdefull}, uint64_t{0xfedcba9876543210ull}, 0, 64);
    case 46: return cuda::bitfield_insert(uint64_t{0x0000000000000000ull}, uint64_t{0xffffffffffffffffull}, 63, 1);
    case 47:
#ifdef CUDA_EMU_BIT_FAULT_WRONG_VALUE
      return cuda::bitfield_insert(uint64_t{0x0123456789abcdefull}, uint64_t{0x0000000000000a5bull}, 21, 12);
#else
      return cuda::bitfield_insert(uint64_t{0x0123456789abcdefull}, uint64_t{0x0000000000000a5bull}, 20, 12);
#endif

    // Group 3: bitmask (48..63)
    case 48: return cuda::bitmask<>(0, 32);
    case 49: return cuda::bitmask<uint8_t>(0, 0);
    case 50: return cuda::bitmask<uint8_t>(8, 0);
    case 51: return cuda::bitmask<uint8_t>(0, 8);
    case 52: return cuda::bitmask<uint8_t>(7, 1);
    case 53: return cuda::bitmask<uint16_t>(4, 8);
    case 54: return cuda::bitmask<uint16_t>(16, 0);
    case 55: return cuda::bitmask<uint16_t>(0, 16);
    case 56: return cuda::bitmask<uint32_t>(0, 0);
    case 57: return cuda::bitmask<uint32_t>(32, 0);
    case 58: return cuda::bitmask<uint32_t>(31, 1);
    case 59: return cuda::bitmask<uint32_t>(8, 16);
    case 60: return cuda::bitmask<uint64_t>(0, 0);
    case 61: return cuda::bitmask<uint64_t>(64, 0);
    case 62: return cuda::bitmask<uint64_t>(0, 64);
    case 63: return cuda::bitmask<uint64_t>(52, 12);
  }
  return 0;
}

}  // namespace libcudacxx_bit_cases
