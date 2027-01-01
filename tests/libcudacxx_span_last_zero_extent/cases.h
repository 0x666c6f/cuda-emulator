// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/span> fixed-extent last<0>() from nonempty spans.
#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

namespace span_last_zero_extent_checks {

struct alignas(8) Item {
  uint32_t id;
  uint32_t val;
};
static_assert(sizeof(Item) == 8);

using Span6 = cuda::std::span<Item, 6>;
using Span4 = cuda::std::span<Item, 4>;
using Span1 = cuda::std::span<Item, 1>;
using CSpan6 = cuda::std::span<const Item, 6>;
using Span0 = cuda::std::span<Item, 0>;
using CSpan0 = cuda::std::span<const Item, 0>;
using SpanD = cuda::std::span<Item>;
using CSpanD = cuda::std::span<const Item>;
using SpanI8 = cuda::std::span<int32_t, 8>;
using CSpanI8 = cuda::std::span<const int32_t, 8>;
using SpanB16 = cuda::std::span<uint8_t, 16>;

static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().last<0>()), Span0>);
static_assert(decltype(cuda::std::declval<Span6>().last<0>())::extent == 0);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span1>().last<0>()), Span0>);
static_assert(decltype(cuda::std::declval<Span1>().last<0>())::extent == 0);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().last<0>()), Span0>);
static_assert(decltype(cuda::std::declval<SpanD>().last<0>())::extent == 0);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpan6>().last<0>()), CSpan0>);
static_assert(decltype(cuda::std::declval<CSpan6>().last<0>())::extent == 0);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpanD>().last<0>()), CSpan0>);
static_assert(decltype(cuda::std::declval<CSpanD>().last<0>())::extent == 0);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanI8>().last<0>()), cuda::std::span<int32_t, 0>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanB16>().last<0>()), cuda::std::span<uint8_t, 0>>);

static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan<2, 3>().last<0>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().subspan(1, 4).last<0>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().last<0>().last<0>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<Span6>().last<0>())),
                                   cuda::std::span<const cuda::std::byte, 0>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_writable_bytes(cuda::std::declval<Span6>().last<0>())),
                                   cuda::std::span<cuda::std::byte, 0>>);
static_assert(cuda::std::is_convertible_v<Span0, CSpan0>);
static_assert(cuda::std::is_convertible_v<Span0, CSpanD>);
static_assert(!cuda::std::is_convertible_v<CSpan0, Span0>);
static_assert(!cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().last<0>()), Span1>);
static_assert(!cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().last<0>()), SpanD>);

#ifdef CUDA_EMU_SPANL0_FAULT_DROP_CONST
inline Span0 bad_drop_const_last0(CSpan6 s) { return s.last<0>(); }
#endif

#ifdef CUDA_EMU_SPANL0_FAULT_WRONG_STATIC_EXTENT
static_assert(decltype(cuda::std::declval<Span6>().last<0>())::extent == cuda::std::dynamic_extent);
#endif

#ifdef CUDA_EMU_SPANL0_FAULT_OOB_LAST_EXTENT
inline auto bad_oob_last_extent(Span6 s) { return s.last<7>(); }
#endif

#ifdef __CUDACC__
#define SPAN_L0_HD __host__ __device__
#else
#define SPAN_L0_HD
#endif

template <class T, size_t E, class BaseT>
SPAN_L0_HD inline uint64_t pack_last0(cuda::std::span<T, E> z, const BaseT* base, const BaseT* parent_end) noexcept {
  const uint64_t ext_tag = (E == 0) ? 1ull : 2ull;
  const uint64_t off = static_cast<uint64_t>(z.data() - base);
  const uint64_t ptr_match = (z.data() == parent_end) ? 1ull : 0ull;
  const uint64_t ok_iter =
      (z.data() != nullptr && z.begin() == z.end() && z.rbegin() == z.rend() && (z.end() - z.begin()) == 0) ? 1ull
                                                                                                            : 0ull;
  return ext_tag * 10000000ull + off * 100000ull + ptr_match * 10000ull + z.size() * 1000ull +
         z.size_bytes() * 100ull + (z.empty() ? 10ull : 0ull) + ok_iter;
}

SPAN_L0_HD inline uint64_t eval_case(int idx) noexcept {
  Item buf[6] = {{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {6, 60}};
  const Item cbuf[6] = {{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {6, 60}};
  int32_t ibuf[8] = {10, 20, 30, 40, 50, 60, 70, 80};
  const int32_t cibuf[8] = {10, 20, 30, 40, 50, 60, 70, 80};
  uint8_t bbuf[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

  Span6 s6{buf};
  CSpan6 cs6{cbuf};
  SpanD sd{buf, 6};
  SpanI8 si8{ibuf};
  CSpanI8 csi8{cibuf};
  SpanB16 sb16{bbuf};

  switch (idx) {
    // Group 0: static_nonempty_last0 (0..7)
    case 0: {
#ifdef CUDA_EMU_SPANL0_FAULT_BASE_PTR_SUBST
      Span0 z{s6.data(), 0};
#else
      auto z = s6.last<0>();
#endif
      return pack_last0(z, buf, s6.data() + s6.size());
    }
    case 1: {
      Span1 p{buf + 3, 1};
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 2: {
      Span4 p{buf + 2, 4};
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 3: return pack_last0(si8.last<0>(), ibuf, si8.data() + si8.size());
    case 4: {
      cuda::std::span<int32_t, 3> p{ibuf + 2, 3};
      return pack_last0(p.last<0>(), ibuf, p.data() + p.size());
    }
    case 5: {
      cuda::std::span<int32_t, 1> p{ibuf + 7, 1};
      return pack_last0(p.last<0>(), ibuf, p.data() + p.size());
    }
    case 6: return pack_last0(sb16.last<0>(), bbuf, sb16.data() + sb16.size());
    case 7: {
      cuda::std::span<uint8_t, 5> p{bbuf + 6, 5};
      return pack_last0(p.last<0>(), bbuf, p.data() + p.size());
    }

    // Group 1: dynamic_nonempty_last0 (8..15)
    case 8: return pack_last0(sd.last<0>(), buf, sd.data() + sd.size());
    case 9: {
      SpanD p{buf + 1, 4};
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 10: {
      SpanD p{buf + 4, 2};
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 11: {
      SpanD p{buf + 5, 1};
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 12: {
      cuda::std::span<int32_t> p{ibuf, 8};
      return pack_last0(p.last<0>(), ibuf, p.data() + p.size());
    }
    case 13: {
      cuda::std::span<int32_t> p{ibuf + 3, 4};
      return pack_last0(p.last<0>(), ibuf, p.data() + p.size());
    }
    case 14: {
      cuda::std::span<uint8_t> p{bbuf + 7, 9};
      return pack_last0(p.last<0>(), bbuf, p.data() + p.size());
    }
    case 15: {
      SpanD p = s6;
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }

    // Group 2: nonzero_subspan_and_chained_last0 (16..23)
    case 16: {
      auto p = s6.subspan<2, 3>();
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 17: {
      auto p = s6.subspan<4>();
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 18: {
      auto p = s6.first<3>();
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 19: {
      auto p = sd.subspan(1, 4);
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 20: {
      auto p = sd.first(2);
      return pack_last0(p.last<0>(), buf, p.data() + p.size());
    }
    case 21: {
      auto p = s6.subspan<2, 3>();
      return pack_last0(p.last<0>().last<0>(), buf, p.data() + p.size());
    }
    case 22: {
      auto p = sd.subspan(1, 3);
      return pack_last0(p.last<0>().first<0>(), buf, p.data() + p.size());
    }
    case 23: {
      auto p = si8.subspan<2, 5>().last<3>();
      return pack_last0(p.last<0>(), ibuf, p.data() + p.size());
    }

    // Group 3: const_conversion_and_bytes_last0 (24..31)
    case 24: return pack_last0(cs6.last<0>(), cbuf, cs6.data() + cs6.size());
    case 25: {
      CSpanD p{cbuf + 2, 3};
      return pack_last0(p.last<0>(), cbuf, p.data() + p.size());
    }
    case 26: {
      auto p = cs6.subspan<1, 3>();
      return pack_last0(p.last<0>(), cbuf, p.data() + p.size());
    }
    case 27: {
      auto p = csi8.subspan<2, 4>();
      return pack_last0(p.last<0>(), cibuf, p.data() + p.size());
    }
    case 28: {
      auto p = s6.subspan<1, 4>();
      CSpan0 cz = p.last<0>();
      CSpanD cdz = cz;
      const uint64_t ok_dyn =
          (cdz.data() == p.data() + p.size() && cdz.size() == 0 && cdz.size_bytes() == 0 && cdz.empty()) ? 1ull : 0ull;
      return pack_last0(cz, buf, p.data() + p.size()) * 10ull + ok_dyn;
    }
    case 29: {
      auto p = s6.subspan<2, 3>();
      auto bz = cuda::std::as_bytes(p.last<0>());
      const auto* base_b = reinterpret_cast<const cuda::std::byte*>(buf);
      const auto* end_b = reinterpret_cast<const cuda::std::byte*>(p.data() + p.size());
      return pack_last0(bz, base_b, end_b);
    }
    case 30: {
      auto p = si8.subspan<3, 4>();
      auto bz = cuda::std::as_writable_bytes(p.last<0>());
      const auto* base_b = reinterpret_cast<const cuda::std::byte*>(ibuf);
      const auto* end_b = reinterpret_cast<const cuda::std::byte*>(p.data() + p.size());
      return pack_last0(bz, base_b, end_b);
    }
    case 31: {
      auto bz = cuda::std::as_bytes(cs6.last<0>());
      const auto* base_b = reinterpret_cast<const cuda::std::byte*>(cbuf);
      const auto* end_b = reinterpret_cast<const cuda::std::byte*>(cs6.data() + cs6.size());
      return pack_last0(bz, base_b, end_b);
    }
  }
  return 0;
}

}  // namespace span_last_zero_extent_checks
