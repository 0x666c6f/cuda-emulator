// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/bit> C++20 cuda::std::bit_cast same-size array and aggregate conversions.
#pragma once

#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace bit_cast_array_words_checks {

static_assert(__cplusplus >= 202002L, "requires C++20");

struct PackedHeader {
  uint16_t tag;
  uint16_t flags;
  uint32_t seq;
};
static_assert(sizeof(PackedHeader) == 8 && cuda::std::is_trivially_copyable_v<PackedHeader>);

struct NestedAgg {
  cuda::std::array<uint8_t, 4> bytes;
  uint32_t word;
};
static_assert(sizeof(NestedAgg) == 8 && cuda::std::is_trivially_copyable_v<NestedAgg>);

struct Pair64 {
  uint64_t lo;
  uint64_t hi;
};
static_assert(sizeof(Pair64) == 16 && cuda::std::is_trivially_copyable_v<Pair64>);

struct FourBytes {
  uint8_t b0, b1, b2, b3;
};
static_assert(sizeof(FourBytes) == 4 && cuda::std::is_trivially_copyable_v<FourBytes>);

struct FloatPair {
  float a;
  float b;
};
static_assert(sizeof(FloatPair) == 8 && cuda::std::is_trivially_copyable_v<FloatPair>);

struct DoubleTag {
  double val;
  uint64_t tag;
};
static_assert(sizeof(DoubleTag) == 16 && cuda::std::is_trivially_copyable_v<DoubleTag>);

static_assert(cuda::std::bit_cast<uint64_t>(cuda::std::array<uint8_t, 8>{0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23,
                                                                         0x01}) == 0x0123456789ABCDEFull);
static_assert(cuda::std::bit_cast<uint64_t>(PackedHeader{0x1234u, 0x5678u, 0x9ABCDEF0u}) == 0x9ABCDEF056781234ull);
static_assert(cuda::std::bit_cast<PackedHeader>(0x9ABCDEF056781234ull).seq == 0x9ABCDEF0u);
static_assert(cuda::std::bit_cast<cuda::std::array<uint32_t, 4>>(Pair64{0x1122334455667788ull, 0x99AABBCCDDEEFF00ull})[3] ==
              0x99AABBCCu);
static_assert(cuda::std::bit_cast<uint64_t>(cuda::std::array<float, 2>{-0.0f, +0.0f}) == 0x0000000080000000ull);

#ifdef CUDA_EMU_BCAW_FAULT_WRONG_SIZE_ARRAY
inline auto bad_wrong_size_array(uint64_t x) { return cuda::std::bit_cast<cuda::std::array<uint8_t, 7>>(x); }
#endif

#ifdef CUDA_EMU_BCAW_FAULT_WRONG_SIZE_AGGREGATE
inline PackedHeader bad_wrong_size_agg(const cuda::std::array<uint32_t, 3>& a) {
  return cuda::std::bit_cast<PackedHeader>(a);
}
#endif

#ifdef CUDA_EMU_BCAW_FAULT_NON_TRIVIAL_AGG
struct NonTrivialAgg {
  uint32_t a;
  uint32_t b;
  NonTrivialAgg(uint32_t x, uint32_t y) : a(x), b(y) {}
  NonTrivialAgg(const NonTrivialAgg& o) : a(o.a), b(o.b) {}
};
static_assert(sizeof(NonTrivialAgg) == 8);
inline auto bad_non_trivial_agg(const NonTrivialAgg& x) {
  return cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(x);
}
#endif

#ifdef __CUDACC__
#define BCA_HD __host__ __device__
#else
#define BCA_HD
#endif

BCA_HD inline uint64_t eval_case(int idx) noexcept {
  constexpr uint64_t K = 0x0123456789ABCDEFull;
  switch (idx) {
    // Group 0: word_array_byte_order (0..7)
    case 0: {
      volatile uint64_t v = K;
      auto a = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(static_cast<uint64_t>(v));
#ifdef CUDA_EMU_BCAW_FAULT_BYTE_SWAP
      uint8_t tmp = a[0];
      a[0] = a[7];
      a[7] = tmp;
#endif
      return cuda::std::bit_cast<uint64_t>(a);
    }
    case 1: {
      auto a = cuda::std::bit_cast<cuda::std::array<uint16_t, 4>>(K);
      return cuda::std::bit_cast<uint64_t>(a);
    }
    case 2: {
      auto a = cuda::std::bit_cast<cuda::std::array<uint32_t, 2>>(K);
      return cuda::std::bit_cast<uint64_t>(a);
    }
    case 3: {
      auto a = cuda::std::bit_cast<cuda::std::array<cuda::std::byte, 8>>(K);
      return cuda::std::bit_cast<uint64_t>(a);
    }
    case 4: {
      cuda::std::array<uint8_t, 8> a = {0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01};
      return cuda::std::bit_cast<uint64_t>(a);
    }
    case 5: {
      cuda::std::array<uint16_t, 4> a16 = {0xCDEFu, 0x89ABu, 0x4567u, 0x0123u};
      auto a32 = cuda::std::bit_cast<cuda::std::array<uint32_t, 2>>(a16);
      return cuda::std::bit_cast<uint64_t>(a32);
    }
    case 6: {
      cuda::std::array<int8_t, 8> a = {-1, -2, -3, -4, 1, 2, 3, 4};
      return cuda::std::bit_cast<uint64_t>(a);
    }
    case 7: {
      uint32_t w = 0xDEADBEEFu;
      auto a8 = cuda::std::bit_cast<cuda::std::array<uint8_t, 4>>(w);
      auto a16 = cuda::std::bit_cast<cuda::std::array<uint16_t, 2>>(a8);
      return cuda::std::bit_cast<uint32_t>(a16);
    }

    // Group 1: aggregate_zero_pad_roundtrip (8..15)
    case 8: {
      PackedHeader h{0x1234u, 0x5678u, 0x9ABCDEF0u};
      uint64_t w = cuda::std::bit_cast<uint64_t>(h);
      PackedHeader h2 = cuda::std::bit_cast<PackedHeader>(w);
      return cuda::std::bit_cast<uint64_t>(h2);
    }
    case 9: {
      PackedHeader h{0x1234u, 0x5678u, 0x9ABCDEF0u};
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(h);
      return cuda::std::bit_cast<uint64_t>(b);
    }
    case 10: {
      PackedHeader h = cuda::std::bit_cast<PackedHeader>(0xFEDCBA9876543210ull);
      auto a16 = cuda::std::bit_cast<cuda::std::array<uint16_t, 4>>(h);
      return cuda::std::bit_cast<uint64_t>(a16);
    }
    case 11: {
      NestedAgg n{{0x11, 0x22, 0x33, 0x44}, 0x55667788u};
      return cuda::std::bit_cast<uint64_t>(n);
    }
    case 12: {
      NestedAgg n{{0x11, 0x22, 0x33, 0x44}, 0x55667788u};
      PackedHeader h = cuda::std::bit_cast<PackedHeader>(n);
      NestedAgg n2 = cuda::std::bit_cast<NestedAgg>(h);
      return cuda::std::bit_cast<uint64_t>(n2);
    }
    case 13: {
      Pair64 p{0x0102030405060708ull, 0x1112131415161718ull};
      auto a32 = cuda::std::bit_cast<cuda::std::array<uint32_t, 4>>(p);
      Pair64 p2 = cuda::std::bit_cast<Pair64>(a32);
      return p2.lo ^ (p2.hi * 3ull);
    }
    case 14: {
      Pair64 p{0x0102030405060708ull, 0x1112131415161718ull};
      auto a8 = cuda::std::bit_cast<cuda::std::array<uint8_t, 16>>(p);
      auto a64 = cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(a8);
      return a64[0] ^ (a64[1] * 3ull);
    }
    case 15: {
      FourBytes fb{0xAA, 0xBB, 0xCC, 0xDD};
      uint32_t w = cuda::std::bit_cast<uint32_t>(fb);
      FourBytes fb2 = cuda::std::bit_cast<FourBytes>(w);
      return cuda::std::bit_cast<uint32_t>(fb2);
    }

    // Group 2: float_array_aggregate_specials (16..23)
    case 16: {
      cuda::std::array<float, 2> fa = {-0.0f, +0.0f};
      uint64_t w = cuda::std::bit_cast<uint64_t>(fa);
      auto fa2 = cuda::std::bit_cast<cuda::std::array<float, 2>>(w);
      return cuda::std::bit_cast<uint64_t>(fa2);
    }
    case 17: {
      cuda::std::array<uint32_t, 2> raw = {0x7FC00001u, 0xFFC0BEEFu};
      auto fa = cuda::std::bit_cast<cuda::std::array<float, 2>>(raw);
      return cuda::std::bit_cast<uint64_t>(fa);
    }
    case 18: {
      cuda::std::array<uint32_t, 2> raw = {0x7F800001u, 0x80000001u};
      auto fa = cuda::std::bit_cast<cuda::std::array<float, 2>>(raw);
      auto raw2 = cuda::std::bit_cast<cuda::std::array<uint32_t, 2>>(fa);
      return cuda::std::bit_cast<uint64_t>(raw2);
    }
    case 19: {
      FloatPair fp{-0.0f, +0.0f};
      uint64_t w = cuda::std::bit_cast<uint64_t>(fp);
      FloatPair fp2 = cuda::std::bit_cast<FloatPair>(w);
      return cuda::std::bit_cast<uint64_t>(fp2);
    }
    case 20: {
      FloatPair fp = cuda::std::bit_cast<FloatPair>(0xFF8000007F800000ull);
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(fp);
      return cuda::std::bit_cast<uint64_t>(b);
    }
    case 21: {
      cuda::std::array<uint64_t, 2> raw = {0x8000000000000000ull, 0xFFF8000000123456ull};
      auto da = cuda::std::bit_cast<cuda::std::array<double, 2>>(raw);
      auto raw2 = cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(da);
      return raw2[0] ^ (raw2[1] >> 1);
    }
    case 22: {
      DoubleTag dt{cuda::std::bit_cast<double>(0x7FF8000000000001ull), 0x123456789ABCDEF0ull};
      auto raw = cuda::std::bit_cast<cuda::std::array<uint64_t, 2>>(dt);
      return raw[0] ^ (raw[1] >> 1);
    }
    case 23: {
      FloatPair fp{-0.0f, cuda::std::bit_cast<float>(0x7FD55555u)};
      auto b = cuda::std::bit_cast<cuda::std::array<cuda::std::byte, 8>>(fp);
      return cuda::std::bit_cast<uint64_t>(b);
    }

    // Group 3: nested_arrays_and_const_sources (24..31)
    case 24: {
      const cuda::std::array<uint8_t, 8> ca = {0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80};
      return cuda::std::bit_cast<uint64_t>(ca);
    }
    case 25: {
      const PackedHeader ch{0xA1B2u, 0xC3D4u, 0xE5F60718u};
      auto b = cuda::std::bit_cast<cuda::std::array<cuda::std::byte, 8>>(ch);
      return cuda::std::bit_cast<uint64_t>(b);
    }
    case 26: {
      cuda::std::array<cuda::std::array<uint8_t, 4>, 2> m = {{{0x01, 0x02, 0x03, 0x04}, {0x05, 0x06, 0x07, 0x08}}};
      auto a32 = cuda::std::bit_cast<cuda::std::array<uint32_t, 2>>(m);
      return cuda::std::bit_cast<uint64_t>(a32);
    }
    case 27: {
      cuda::std::array<cuda::std::array<uint16_t, 2>, 2> m = {{{0x1111u, 0x2222u}, {0x3333u, 0x4444u}}};
      PackedHeader h = cuda::std::bit_cast<PackedHeader>(m);
      return cuda::std::bit_cast<uint64_t>(h);
    }
    case 28: {
      cuda::std::array<uint32_t, 1> a1 = {0xCAFEBABEu};
      uint32_t w = cuda::std::bit_cast<uint32_t>(a1);
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 4>>(w);
      return cuda::std::bit_cast<uint32_t>(b);
    }
    case 29: {
      cuda::std::array<int16_t, 4> s16 = {-1, 0, 1, -32768};
      uint64_t w = cuda::std::bit_cast<uint64_t>(s16);
      auto s16_2 = cuda::std::bit_cast<cuda::std::array<int16_t, 4>>(w);
      return cuda::std::bit_cast<uint64_t>(s16_2);
    }
    case 30: {
      Pair64 p{0x13579BDF2468ACE0ull, 0xFDB97531ECA86420ull};
      auto hs = cuda::std::bit_cast<cuda::std::array<PackedHeader, 2>>(p);
      Pair64 p2 = cuda::std::bit_cast<Pair64>(hs);
      return p2.lo ^ (p2.hi * 3ull);
    }
    case 31: {
      auto b = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(0x8877665544332211ull);
      auto h = cuda::std::bit_cast<PackedHeader>(b);
      auto a16 = cuda::std::bit_cast<cuda::std::array<uint16_t, 4>>(h);
      auto n = cuda::std::bit_cast<NestedAgg>(a16);
      return cuda::std::bit_cast<uint64_t>(n);
    }
  }
  return 0;
}

}  // namespace bit_cast_array_words_checks
