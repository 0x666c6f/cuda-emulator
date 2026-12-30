// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/span> compile-signature checks, invalid-conversion controls,
// and 32 runtime cases (extents, static/dynamic subspan, cv conversions, byte views).
#pragma once

#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

namespace libcudacxx_span_cases {

using Span8 = cuda::std::span<uint32_t, 8>;
using CSpan8 = cuda::std::span<const uint32_t, 8>;
using SpanD = cuda::std::span<uint32_t>;
using CSpanD = cuda::std::span<const uint32_t>;
using Span0 = cuda::std::span<uint32_t, 0>;

// 1. Extent & layout compile-time signatures:
static_assert(Span8::extent == 8);
static_assert(CSpan8::extent == 8);
static_assert(SpanD::extent == cuda::std::dynamic_extent);
static_assert(CSpanD::extent == cuda::std::dynamic_extent);
static_assert(Span0::extent == 0);
static_assert(sizeof(Span8) == sizeof(uint32_t*));
static_assert(sizeof(SpanD) == 2 * sizeof(uint32_t*));

// 2. Subspan / first / last return-type & extent propagation:
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span8>().first<3>()), cuda::std::span<uint32_t, 3>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span8>().last<2>()), cuda::std::span<uint32_t, 2>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span8>().subspan<2, 4>()), cuda::std::span<uint32_t, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span8>().subspan<3>()), cuda::std::span<uint32_t, 5>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span8>().first(3)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span8>().last(2)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span8>().subspan(2, 4)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().subspan<2, 4>()), cuda::std::span<uint32_t, 4>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().subspan<3>()), SpanD>);

// 3. CV and static/dynamic conversion traits:
static_assert(cuda::std::is_convertible_v<Span8, CSpan8>);
static_assert(cuda::std::is_convertible_v<Span8, SpanD>);
static_assert(cuda::std::is_convertible_v<Span8, CSpanD>);
static_assert(cuda::std::is_convertible_v<SpanD, CSpanD>);
static_assert(!cuda::std::is_convertible_v<CSpan8, Span8>);
static_assert(!cuda::std::is_convertible_v<CSpanD, SpanD>);
static_assert(!cuda::std::is_convertible_v<SpanD, Span8>);
static_assert(cuda::std::is_constructible_v<Span8, SpanD>);

// 4. as_bytes / as_writable_bytes signatures:
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<Span8>())),
                                   cuda::std::span<const cuda::std::byte, 32>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<Span8>())),
                                   cuda::std::span<cuda::std::byte, 32>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpanD>())),
                                   cuda::std::span<const cuda::std::byte>>);

// Compile-time invalid-conversion controls:
#ifdef CUDA_EMU_SPAN_FAULT_DROP_CONST
inline Span8 bad_drop_const(CSpan8 s) { return s; }
#endif

#ifdef CUDA_EMU_SPAN_FAULT_DYN_TO_STATIC_IMPLICIT
inline Span8 bad_dyn_to_static(SpanD s) { return s; }
#endif

#ifdef CUDA_EMU_SPAN_FAULT_WRITABLE_BYTES_CONST
inline auto bad_writable_bytes(CSpan8 s) { return cuda::std::as_writable_bytes(s); }
#endif

inline uint64_t weighted_sum(CSpanD s) noexcept {
  uint64_t acc = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    acc += static_cast<uint64_t>(s[i]) * static_cast<uint64_t>(i + 1);
  }
  return acc;
}

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  uint32_t raw[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u};
  cuda::std::array<uint32_t, 8> arr{11u, 21u, 31u, 41u, 51u, 61u, 71u, 81u};
  Span8 s8{raw};
  SpanD sd{raw};

  switch (idx) {
    // Group 0: extents_and_construction (0..7)
    case 0: return s8.size() * 1000ull + s8.size_bytes() * 10ull + (s8.empty() ? 1ull : 0ull);
    case 1: {
      cuda::std::span sa{arr};
      return sa.extent * 1000ull + sa.front() * 10ull + sa.back();
    }
    case 2: {
      SpanD p{raw + 2, 4};
      return p.size() * 1000ull + weighted_sum(p);
    }
    case 3: {
      SpanD p{raw + 1, raw + 6};
      return p.size() * 1000ull + weighted_sum(p);
    }
    case 4: {
      Span0 z0{};
      SpanD zd{};
      return (z0.empty() ? 1ull : 0ull) + (zd.empty() ? 2ull : 0ull) + z0.size_bytes() + zd.size_bytes();
    }
    case 5: {
      SpanD d = s8;
      return d.size() * 1000ull + d.front() * 10ull + d.back();
    }
    case 6: {
      Span8 back{sd};
      return back.size() * 1000ull + back[3] * 10ull + back[7];
    }
    case 7: return s8.front() * 1000ull + s8.back() * 10ull + (s8.data() == raw ? 1ull : 0ull);

    // Group 1: subspan_static (8..15)
    case 8:  return s8.first<3>().extent * 10000ull + weighted_sum(s8.first<3>());
    case 9:  return s8.last<3>().extent * 10000ull + weighted_sum(s8.last<3>());
    case 10: return s8.subspan<2, 4>().extent * 10000ull + weighted_sum(s8.subspan<2, 4>());
    case 11: return s8.subspan<3>().extent * 10000ull + weighted_sum(s8.subspan<3>());
    case 12: {
      auto z = s8.subspan<4, 0>();
      return z.extent * 100ull + (z.empty() ? 1ull : 0ull) + static_cast<uint64_t>(z.data() - raw);
    }
    case 13: {
      auto ch = s8.subspan<1, 6>().last<4>().first<2>();
      return ch.extent * 10000ull + weighted_sum(ch);
    }
    case 14: return (s8.first<0>().empty() ? 1ull : 0ull) + (s8.last<0>().empty() ? 2ull : 0ull);
    case 15: return sd.subspan<2, 3>().extent * 10000ull + weighted_sum(sd.subspan<2, 3>());

    // Group 2: subspan_dynamic (16..23)
    case 16: return sd.first(3).size() * 10000ull + weighted_sum(sd.first(3));
    case 17: return sd.last(3).size() * 10000ull + weighted_sum(sd.last(3));
    case 18: {
#ifdef CUDA_EMU_SPAN_FAULT_WRONG_OFFSET
      auto sub = sd.subspan(3, 4);
#else
      auto sub = sd.subspan(2, 4);
#endif
      return sub.size() * 10000ull + weighted_sum(sub);
    }
    case 19: return sd.subspan(3).size() * 10000ull + weighted_sum(sd.subspan(3));
    case 20: {
      auto z = sd.subspan(8, 0);
      return (z.empty() ? 1ull : 0ull) + static_cast<uint64_t>(z.data() - raw) * 10ull;
    }
    case 21: {
      auto ch = sd.subspan(1, 6).last(4).first(2);
      return ch.size() * 10000ull + weighted_sum(ch);
    }
    case 22: {
      auto sub = sd.subspan(2, 4);
      uint64_t acc = 0, w = 1;
      for (auto it = sub.rbegin(); it != sub.rend(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 23: {
      auto sub = sd.subspan(2, 3);
      sub[1] = 99u;
      return raw[3] * 1000ull + weighted_sum(sd.subspan(2, 3));
    }

    // Group 3: cv_and_bytes (24..31)
    case 24: {
      CSpan8 cs = s8;
      return cs.extent * 10000ull + weighted_sum(cs);
    }
    case 25: {
      CSpanD cs = s8;
      return cs.size() * 10000ull + weighted_sum(cs);
    }
    case 26: {
      CSpanD cs = sd;
      return cs.size() * 10000ull + cs.front() * 100ull + cs.back();
    }
    case 27: {
      auto bs = cuda::std::as_bytes(s8);
      return bs.extent * 1000ull + bs.size() * 10ull + cuda::std::to_integer<uint64_t>(bs[0]);
    }
    case 28: {
      auto bs = cuda::std::as_bytes(CSpanD{arr});
      return bs.size() * 100ull + cuda::std::to_integer<uint64_t>(bs[0]);
    }
    case 29: {
      auto wb = cuda::std::as_writable_bytes(s8.first<1>());
      wb[0] = cuda::std::byte{0x34};
      wb[1] = cuda::std::byte{0x12};
      wb[2] = cuda::std::byte{0x00};
      wb[3] = cuda::std::byte{0x00};
      return raw[0];
    }
    case 30: {
      CSpan8 cs{arr};
      return cs.front() * 1000ull + cs.back() * 10ull + (cs.data() == arr.data() ? 1ull : 0ull);
    }
    case 31: {
      CSpan8 cs{arr};
      uint64_t acc = 0;
      for (uint32_t v : cs.subspan<1, 4>()) acc += v;
      return acc;
    }
  }
  return 0;
}

}  // namespace libcudacxx_span_cases
