// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/span> fixed-extent first<N>() / last<N>() on nonzero-offset subspans and controls.
#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_SPANFV_HD __host__ __device__
#else
#define CUDA_EMU_SPANFV_HD
#endif

namespace span_fixed_view_checks {

struct alignas(8) Pair32 {
  uint32_t lo;
  uint32_t hi;
};

using SpanP10 = cuda::std::span<Pair32, 10>;
using CSpanP10 = cuda::std::span<const Pair32, 10>;
using SpanPD = cuda::std::span<Pair32>;
using CSpanPD = cuda::std::span<const Pair32>;
using SpanI10 = cuda::std::span<int16_t, 10>;
using SpanID = cuda::std::span<int16_t>;

// 1. Exact fixed-extent first<N>/last<N> on nonzero-offset subspan return types:
static_assert(sizeof(Pair32) == 8);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanP10>().subspan<3>().first<4>()),
                                   cuda::std::span<Pair32, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanP10>().subspan<3>().last<4>()),
                                   cuda::std::span<Pair32, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanP10>().subspan<2, 6>().first<3>()),
                                   cuda::std::span<Pair32, 3>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanP10>().subspan<2, 6>().last<3>()),
                                   cuda::std::span<Pair32, 3>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanPD>().subspan(3).first<4>()),
                                   cuda::std::span<Pair32, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanPD>().subspan(3).last<4>()),
                                   cuda::std::span<Pair32, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpanP10>().subspan<3>().last<4>()),
                                   cuda::std::span<const Pair32, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanP10>().subspan<4, 4>().first<0>()),
                                   cuda::std::span<Pair32, 0>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<SpanP10>().subspan<3>().last<4>())),
                                   cuda::std::span<const cuda::std::byte, 32>>);

// 2. Deliberately invalid compile-time OOB / const controls:
#ifdef CUDA_EMU_SPANFV_FAULT_FIRST_OOB
CUDA_EMU_SPANFV_HD inline auto bad_subspan_first_oob(SpanP10 s) { return s.subspan<6>().first<5>(); }
#endif

#ifdef CUDA_EMU_SPANFV_FAULT_LAST_OOB
CUDA_EMU_SPANFV_HD inline auto bad_subspan_last_oob(SpanP10 s) { return s.subspan<2, 3>().last<4>(); }
#endif

#ifdef CUDA_EMU_SPANFV_FAULT_MUTATE_CONST
CUDA_EMU_SPANFV_HD inline void bad_mutate_const_last(CSpanP10 s) { s.subspan<3>().last<4>()[0].lo = 1u; }
#endif

template <cuda::std::size_t E>
CUDA_EMU_SPANFV_HD inline uint64_t pack_pair_view(const Pair32* base, cuda::std::span<const Pair32, E> s) noexcept {
  const uint64_t off = static_cast<uint64_t>(s.data() - base);
  uint64_t sum = 0;
  for (cuda::std::size_t i = 0; i < s.size(); ++i) {
    sum += (static_cast<uint64_t>(s[i].lo) + static_cast<uint64_t>(s[i].hi)) * (i + 1);
  }
  return off * 10000000ull + s.size() * 1000000ull + s.size_bytes() * 10000ull + sum;
}

template <cuda::std::size_t E>
CUDA_EMU_SPANFV_HD inline uint64_t pack_pair_view(const Pair32* base, cuda::std::span<Pair32, E> s) noexcept {
  return pack_pair_view(base, cuda::std::span<const Pair32, E>(s));
}

template <cuda::std::size_t E>
CUDA_EMU_SPANFV_HD inline uint64_t pack_i16_view(const int16_t* base, cuda::std::span<int16_t, E> s) noexcept {
  const uint64_t off = static_cast<uint64_t>(s.data() - base);
  uint64_t sum = 0;
  for (cuda::std::size_t i = 0; i < s.size(); ++i) {
    sum += static_cast<uint64_t>(s[i]) * (i + 1);
  }
  return off * 10000000ull + s.size() * 1000000ull + s.size_bytes() * 10000ull + sum;
}

CUDA_EMU_SPANFV_HD inline uint64_t eval_case(int idx) noexcept {
  Pair32 pbuf[10];
  int16_t ibuf[10];
  for (uint32_t i = 0; i < 10; ++i) {
    pbuf[i] = Pair32{i + 1u, (i + 1u) * 10u};
    ibuf[i] = static_cast<int16_t>((i + 1u) * 3u);
  }
  SpanP10 sp{pbuf};
  CSpanP10 csp{pbuf};
  SpanPD spd{pbuf};
  SpanI10 si{ibuf};
  SpanID sid{ibuf};

  switch (idx) {
    // Group 0: static_subspan_first_last (0..7)
    case 0: {
#ifdef CUDA_EMU_SPANFV_FAULT_WRONG_OFFSET
      auto v = sp.subspan<4>().first<4>();
#else
      auto v = sp.subspan<3>().first<4>();
#endif
      return pack_pair_view(pbuf, v);
    }
    case 1: return pack_pair_view(pbuf, sp.subspan<3>().last<4>());
    case 2: return pack_pair_view(pbuf, sp.subspan<2, 6>().first<3>());
    case 3: return pack_pair_view(pbuf, sp.subspan<2, 6>().last<3>());
    case 4: return pack_pair_view(pbuf, sp.subspan<1, 5>().first<5>());
    case 5: return pack_pair_view(pbuf, sp.subspan<1, 5>().last<5>());
    case 6: return pack_pair_view(pbuf, sp.subspan<4>().first<1>());
    case 7: return pack_pair_view(pbuf, sp.subspan<4>().last<1>());

    // Group 1: dynamic_subspan_fixed_views (8..15)
    case 8:  return pack_pair_view(pbuf, spd.subspan(3).first<4>());
    case 9:  return pack_pair_view(pbuf, spd.subspan(3).last<4>());
    case 10: return pack_pair_view(pbuf, spd.subspan(2, 6).first<3>());
    case 11: return pack_pair_view(pbuf, spd.subspan(2, 6).last<3>());
    case 12: return pack_pair_view(pbuf, spd.subspan(1, 5).first<5>());
    case 13: return pack_pair_view(pbuf, spd.subspan(1, 5).last<5>());
    case 14: return pack_pair_view(pbuf, spd.subspan(5, 3).first<2>());
    case 15: return pack_pair_view(pbuf, spd.subspan(5, 3).last<2>());

    // Group 2: zero_and_nested_fixed_views (16..23)
    case 16: {
      auto v = sp.subspan<4, 4>().first<0>();
      return static_cast<uint64_t>(v.data() - pbuf) * 100ull + v.extent * 10ull + (v.empty() ? 1ull : 0ull);
    }
    case 17: {
      auto v = sp.subspan<4, 4>().last<0>();
      return static_cast<uint64_t>(v.data() - pbuf) * 100ull + v.extent * 10ull + (v.empty() ? 1ull : 0ull);
    }
    case 18: {
      auto v = spd.subspan(3, 5).first<0>();
      return static_cast<uint64_t>(v.data() - pbuf) * 100ull + v.extent * 10ull + (v.empty() ? 1ull : 0ull);
    }
    case 19: {
      auto v = spd.subspan(3, 5).last<0>();
      return static_cast<uint64_t>(v.data() - pbuf) * 100ull + v.extent * 10ull + (v.empty() ? 1ull : 0ull);
    }
    case 20: return pack_pair_view(pbuf, sp.subspan<1, 8>().last<6>().first<4>().last<2>());
    case 21: return pack_pair_view(pbuf, spd.subspan(1, 8).first<6>().last<4>().first<2>());
    case 22: {
      auto v = sp.subspan<2, 6>().last<3>();
      v[1].lo = 77u;
      return static_cast<uint64_t>(&v[1] - pbuf) * 1000ull + pbuf[6].lo;
    }
    case 23: {
      auto v = spd.subspan(2, 6).first<3>();
      v[2].hi = 88u;
      return static_cast<uint64_t>(&v[2] - pbuf) * 1000ull + pbuf[4].hi;
    }

    // Group 3: const_i16_and_bytes (24..31)
    case 24: return pack_pair_view(pbuf, csp.subspan<3>().first<4>());
    case 25: return pack_pair_view(pbuf, csp.subspan<3>().last<4>());
    case 26: return pack_i16_view(ibuf, si.subspan<2, 6>().first<3>());
    case 27: return pack_i16_view(ibuf, si.subspan<2, 6>().last<3>());
    case 28: return pack_i16_view(ibuf, sid.subspan(3).first<4>());
    case 29: return pack_i16_view(ibuf, sid.subspan(3).last<4>());
    case 30: {
      auto b = cuda::std::as_bytes(sp.subspan<3>().last<4>());
      return b.extent * 1000ull + b.size() * 10ull + cuda::std::to_integer<uint64_t>(b[0]);
    }
    case 31: {
      auto b = cuda::std::as_bytes(si.subspan<2, 6>().first<3>());
      return b.extent * 1000ull + b.size() * 10ull + cuda::std::to_integer<uint64_t>(b[0]);
    }
  }
  return 0;
}

}  // namespace span_fixed_view_checks
