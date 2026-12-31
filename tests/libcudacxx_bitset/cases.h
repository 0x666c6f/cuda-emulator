// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/bitset> cross-word indexing, word-boundary shifts, count/all/any/none, and wrong-index controls.
#pragma once

#include <cuda/std/bitset>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_BITSET_HD __host__ __device__
#else
#define CUDA_EMU_BITSET_HD
#endif

namespace bitset_checks {

using BS0 = cuda::std::bitset<0>;
using BS64 = cuda::std::bitset<64>;
using BS65 = cuda::std::bitset<65>;
using BS128 = cuda::std::bitset<128>;
using BS130 = cuda::std::bitset<130>;

// 1. Exact compile-time return-type & signature checks:
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<BS130&>()[64]), BS130::reference>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS130&>()[64]), BS130::const_reference>);
static_assert(cuda::std::is_convertible_v<BS130::const_reference, bool>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS130&>().test(64)), bool>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS130&>().count()), cuda::std::size_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS130&>().size()), cuda::std::size_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS130&>().all()), bool>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS130&>().any()), bool>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS130&>().none()), bool>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS64&>().to_ullong()), unsigned long long>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const BS64&>().to_ulong()), unsigned long>);

// 2. Deliberately wrong const/width compile-time controls:
#ifdef CUDA_EMU_BITSET_FAULT_MUTATE_CONST
CUDA_EMU_BITSET_HD inline void bad_const_index(const BS130& b) { b[64] = true; }
#endif

#ifdef CUDA_EMU_BITSET_FAULT_CROSS_WIDTH_ASSIGN
CUDA_EMU_BITSET_HD inline void bad_width_assign(BS64& a, const BS130& b) { a = b; }
#endif

#ifdef CUDA_EMU_BITSET_FAULT_CROSS_WIDTH_BITWISE
CUDA_EMU_BITSET_HD inline void bad_width_and(const BS65& a, const BS130& b) { (void)(a & b); }
#endif

CUDA_EMU_BITSET_HD inline uint64_t pack_bits(const BS130& b, cuda::std::size_t i0, cuda::std::size_t i1,
                                             cuda::std::size_t i2, cuda::std::size_t i3) noexcept {
  return (b[i0] ? 1ull : 0ull) | (b[i1] ? 2ull : 0ull) | (b[i2] ? 4ull : 0ull) | (b[i3] ? 8ull : 0ull);
}

CUDA_EMU_BITSET_HD inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: word_boundary_indexing (0..7)
    case 0: {
      BS130 b;
      b.set(63);
      b.set(64);
      b.set(127);
      b.set(128);
      b.set(129);
      b.reset(63);
#ifdef CUDA_EMU_BITSET_FAULT_WRONG_INDEX
      const bool target = b[63];
#else
      const bool target = b[64];
#endif
      return (target ? 1000ull : 0ull) + pack_bits(b, 62, 63, 64, 65) * 10ull + pack_bits(b, 126, 127, 128, 129);
    }
    case 1: {
      BS130 b;
      b[63] = true;
      b[64] = true;
      b[128] = true;
      b[64].flip();
      const bool inv64 = ~b[64];
      return (inv64 ? 100ull : 0ull) + pack_bits(b, 63, 64, 127, 128) * 10ull + b.count();
    }
    case 2: {
      BS130 b;
      b.set(0);
      b.set(63);
      b.set(64);
      b.set(129);
      const BS130& cb = b;
      return (cb.test(0) ? 1ull : 0ull) + (cb.test(63) ? 2ull : 0ull) +
             (cb.test(64) ? 4ull : 0ull) + (cb.test(129) ? 8ull : 0ull) +
             (cb.test(65) ? 16ull : 0ull);
    }
    case 3: {
      BS65 b;
      b[63] = true;
      b[64] = true;
      b.reset(63);
      return (b[63] ? 10ull : 0ull) + (b[64] ? 20ull : 0ull) + b.count();
    }
    case 4: {
      BS130 b(0x8000000000000001ull);
      b.flip(63);
      b.flip(64);
      return pack_bits(b, 0, 62, 63, 64) * 100ull + b.count();
    }
    case 5: {
      BS130 b;
      for (cuda::std::size_t i = 60; i < 68; ++i) b.set(i, (i & 1u) != 0);
      for (cuda::std::size_t i = 126; i < 130; ++i) b.set(i, (i & 1u) == 0);
      return pack_bits(b, 61, 62, 63, 64) * 100ull + pack_bits(b, 126, 127, 128, 129) * 10ull + b.count();
    }
    case 6: {
      BS130 b;
      b.set(64);
      b[128] = b[64];
      b[64] = false;
      return (b[64] ? 100ull : 0ull) + (b[128] ? 10ull : 0ull) + b.count();
    }
    case 7: {
      BS128 b;
      b.set(63);
      b.set(64);
      b.set(127);
      return (b.test(63) ? 1ull : 0ull) + (b.test(64) ? 2ull : 0ull) +
             (b.test(127) ? 4ull : 0ull) + b.count() * 10ull;
    }

    // Group 1: cross_word_shifts (8..15)
    case 8: {
      BS130 b;
      b.set(63);
      b <<= 1;
      return (b[63] ? 100ull : 0ull) + (b[64] ? 10ull : 0ull) + b.count();
    }
    case 9: {
      BS130 b;
      b.set(64);
      b >>= 1;
      return (b[63] ? 100ull : 0ull) + (b[64] ? 10ull : 0ull) + b.count();
    }
    case 10: {
      BS130 b(0x8000000000000005ull);
      BS130 s = b << 64;
      return (s[64] ? 1ull : 0ull) + (s[66] ? 2ull : 0ull) + (s[127] ? 4ull : 0ull) +
             (s[0] ? 8ull : 0ull) + s.count() * 100ull;
    }
    case 11: {
      BS130 b;
      b.set(63);
      b.set(64);
      b.set(65);
      BS130 s = b << 65;
      return (s[128] ? 1ull : 0ull) + (s[129] ? 2ull : 0ull) + s.count() * 100ull;
    }
    case 12: {
      BS130 b;
      b.set(128);
      b.set(129);
      BS130 s = b >> 64;
      return (s[64] ? 1ull : 0ull) + (s[65] ? 2ull : 0ull) + (s[128] ? 4ull : 0ull) + s.count() * 100ull;
    }
    case 13: {
      BS130 b;
      b.set(129);
      BS130 s = b >> 129;
      return (s[0] ? 10ull : 0ull) + s.count();
    }
    case 14: {
      BS130 b;
      b.set();
      BS130 sl = b << 130;
      BS130 sr = b >> 130;
      return (sl.none() ? 1ull : 0ull) + (sr.none() ? 2ull : 0ull) + (sl.count() + sr.count()) * 10ull;
    }
    case 15: {
      BS65 b;
      b.set(64);
      BS65 s1 = b << 1;
      BS65 s2 = b >> 1;
      return (s1.none() ? 1ull : 0ull) + (s2[63] ? 2ull : 0ull) + s2.count() * 10ull;
    }

    // Group 2: count_all_any_none (16..23)
    case 16: {
      BS0 b;
      return b.size() * 1000ull + b.count() * 100ull + (b.all() ? 4ull : 0ull) +
             (b.any() ? 2ull : 0ull) + (b.none() ? 1ull : 0ull);
    }
    case 17: {
      BS130 b;
      b.set();
      return b.count() * 10ull + (b.all() ? 4ull : 0ull) + (b.any() ? 2ull : 0ull) + (b.none() ? 1ull : 0ull);
    }
    case 18: {
      BS130 b;
      b.flip();
      return b.count() * 10ull + (b.all() ? 4ull : 0ull) + (b.any() ? 2ull : 0ull) + (b.none() ? 1ull : 0ull);
    }
    case 19: {
      BS130 b;
      b.set();
      b.reset(129);
      return b.count() * 10ull + (b.all() ? 4ull : 0ull) + (b.any() ? 2ull : 0ull) + (b.none() ? 1ull : 0ull);
    }
    case 20: {
      BS65 b;
      b.flip();
      return b.count() * 10ull + (b.all() ? 4ull : 0ull) + (b.any() ? 2ull : 0ull) + (b.none() ? 1ull : 0ull);
    }
    case 21: {
      BS128 b;
      b.set();
      b.flip(64);
      return b.count() * 10ull + (b.all() ? 4ull : 0ull) + (b.any() ? 2ull : 0ull);
    }
    case 22: {
      BS130 b;
      b.set(129);
      return b.count() * 10ull + (b.all() ? 4ull : 0ull) + (b.any() ? 2ull : 0ull) + (b.none() ? 1ull : 0ull);
    }
    case 23: {
      BS64 b(0xFFFFFFFFFFFFFFFFull);
      return b.count() * 10ull + (b.all() ? 4ull : 0ull) + (b.any() ? 2ull : 0ull) + (b.none() ? 1ull : 0ull);
    }

    // Group 3: bitwise_and_partial_top_word (24..31)
    case 24: {
      BS130 a, b;
      a.set(63); a.set(64); a.set(128);
      b.set(64); b.set(128); b.set(129);
      return (a & b).count() * 100ull + (a | b).count() * 10ull + (a ^ b).count();
    }
    case 25: {
      BS130 a;
      a.set(64);
      a.set(129);
      BS130 na = ~a;
      return na.count() * 10ull + ((a & na).none() ? 1ull : 0ull) + ((a | na).all() ? 2ull : 0ull);
    }
    case 26: {
      BS130 a;
      a.set();
      BS130 b;
      b.flip();
      return (a == b ? 1ull : 0ull) + (a != b ? 2ull : 0ull) + ((a ^ b).none() ? 4ull : 0ull);
    }
    case 27: {
      BS130 a;
      a.set();
      a <<= 1;
      a >>= 1;
      return a.count() * 10ull + (a[129] ? 1ull : 0ull) + (a[128] ? 2ull : 0ull);
    }
    case 28: {
      BS64 b(0x0123456789ABCDEFull);
      return static_cast<uint64_t>(b.to_ullong());
    }
    case 29: {
      BS130 b(0xCAFEBABE12345678ull);
      b.set(64);
      b.reset(64);
      return static_cast<uint64_t>(b.to_ullong());
    }
    case 30: {
      BS130 a;
      for (cuda::std::size_t i = 0; i < 130; i += 3) a.set(i);
      BS130 b = ~a;
      return a.count() * 1000ull + b.count();
    }
    case 31: {
      BS130 a;
      a.set(0); a.set(63); a.set(64); a.set(127); a.set(128); a.set(129);
      BS130 b = a;
      b.reset();
      return a.count() * 100ull + b.count() * 10ull + (b.none() ? 1ull : 0ull);
    }
  }
  return 0;
}

}  // namespace bitset_checks
