// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/span> device-callable iteration & element-access checks:
// empty & nonempty spans, shallow-const span<T> vs span<const T>, random-access iterator
// arithmetic, const-mutation controls, and off-by-one control.
#pragma once

#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/iterator>
#include <cuda/std/span>
#include <cuda/std/type_traits>

namespace libcudacxx_span_iter_cases {

using Span6 = cuda::std::span<uint32_t, 6>;
using CSpan6 = cuda::std::span<const uint32_t, 6>;
using SpanD = cuda::std::span<uint32_t>;
using CSpanD = cuda::std::span<const uint32_t>;
using Span0 = cuda::std::span<uint32_t, 0>;
using CSpan0 = cuda::std::span<const uint32_t, 0>;

// Element-access & iterator compile-time signatures (shallow const vs const element type):
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Span6&>()[0]), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const CSpan6&>()[0]), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const SpanD&>().front()), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const CSpanD&>().front()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const SpanD&>().back()), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const CSpanD&>().back()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Span6&>().at(0)), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const CSpan6&>().at(0)), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Span6&>().data()), uint32_t*>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const CSpan6&>().data()), const uint32_t*>);

static_assert(noexcept(cuda::std::declval<const CSpan6&>()[0]));
static_assert(noexcept(cuda::std::declval<const CSpan6&>().front()));
static_assert(noexcept(cuda::std::declval<const CSpan6&>().back()));
static_assert(noexcept(cuda::std::declval<const CSpan6&>().data()));
static_assert(noexcept(cuda::std::declval<const CSpan6&>().begin()));
static_assert(noexcept(cuda::std::declval<const CSpan6&>().end()));
static_assert(noexcept(cuda::std::declval<const CSpan6&>().rbegin()));
static_assert(noexcept(cuda::std::declval<const CSpan6&>().rend()));
static_assert(noexcept(cuda::std::declval<const CSpan0&>().begin()));
static_assert(noexcept(cuda::std::declval<const CSpan0&>().end()));

static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<CSpan6>().begin()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<Span6>().begin()), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<CSpanD>().rbegin()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<SpanD>().rbegin()), uint32_t&>);

// Compile-time const-element mutation controls:
#ifdef CUDA_EMU_SPAN_ITER_FAULT_MUTATE_INDEX
inline void bad_mutate_index(CSpan6 s) { s[0] = 1u; }
#endif

#ifdef CUDA_EMU_SPAN_ITER_FAULT_MUTATE_FRONT
inline void bad_mutate_front(CSpanD s) { s.front() = 1u; }
#endif

#ifdef CUDA_EMU_SPAN_ITER_FAULT_MUTATE_ITER
inline void bad_mutate_iter(CSpan6 s) { *s.begin() = 1u; }
#endif

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  uint32_t raw[6] = {10u, 20u, 30u, 40u, 50u, 60u};
  const uint32_t craw[6] = {11u, 22u, 33u, 44u, 55u, 66u};
  const Span6 ms6{raw};
  const CSpan6 cs6{craw};
  const SpanD msd{raw};
  const CSpanD csd{craw};
  const Span0 z0{};
  const CSpan0 cz0{};
  const SpanD zd{};
  const CSpanD czd{craw + 3, 0};

  switch (idx) {
    // Group 0: forward_iteration (0..7)
    case 0: {
      uint64_t acc = 0, w = 1;
#ifdef CUDA_EMU_SPAN_ITER_FAULT_OFF_BY_ONE
      for (auto it = ms6.begin(); it != ms6.end() - 1; ++it, ++w) acc += (*it) * w;
#else
      for (auto it = ms6.begin(); it != ms6.end(); ++it, ++w) acc += (*it) * w;
#endif
      return acc;
    }
    case 1: {
      uint64_t acc = 0, w = 1;
      for (auto it = cs6.begin(); it != cs6.end(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 2: {
      uint64_t acc = 0, w = 1;
      for (auto it = cuda::std::cbegin(msd); it != cuda::std::cend(msd); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 3: {
      uint64_t acc = 0, w = 1;
      for (auto it = cuda::std::cbegin(csd); it != cuda::std::cend(csd); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 4: {
      uint64_t h = 0;
      for (const uint32_t& v : cs6) h = h * 31ull + v;
      return h;
    }
    case 5: {
      for (auto it = ms6.begin(); it != ms6.end(); ++it) *it += 3u;
      return ms6[0] * 100ull + ms6[5];
    }
    case 6: {
      auto it = cs6.begin();
      return (it + 2)[1] * 1000ull + *(cuda::std::next(it, 4)) * 10ull +
             static_cast<uint64_t>(cuda::std::distance(cs6.begin(), cs6.end()));
    }
    case 7: {
      auto b = csd.begin();
      auto e = csd.end();
      uint64_t bits = 0;
      if (b < e) bits |= 1ull << 0;
      if (b + 6 == e) bits |= 1ull << 1;
      if (e - b == 6) bits |= 1ull << 2;
      if (*cuda::std::prev(e, 2) == 55u) bits |= 1ull << 3;
      return bits;
    }

    // Group 1: reverse_iteration (8..15)
    case 8: {
      uint64_t acc = 0, w = 1;
      for (auto it = ms6.rbegin(); it != ms6.rend(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 9: {
      uint64_t acc = 0, w = 1;
      for (auto it = cs6.rbegin(); it != cs6.rend(); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 10: {
      uint64_t acc = 0, w = 1;
      for (auto it = cuda::std::crbegin(msd); it != cuda::std::crend(msd); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 11: {
      uint64_t acc = 0, w = 1;
      for (auto it = cuda::std::crbegin(csd); it != cuda::std::crend(csd); ++it, ++w) acc += (*it) * w;
      return acc;
    }
    case 12: {
      for (auto it = msd.rbegin(); it != msd.rend(); ++it) *it += 5u;
      return msd.front() * 100ull + msd.back();
    }
    case 13: {
      auto rb = cs6.rbegin();
      auto re = cs6.rend();
      return rb[0] * 1000ull + rb[5] * 10ull + static_cast<uint64_t>(re - rb);
    }
    case 14: {
      auto it = csd.rbegin();
      cuda::std::advance(it, 3);
      return *it * 100ull + *(it + 2);
    }
    case 15: return static_cast<uint64_t>(ms6.rend() - ms6.rbegin()) * 100ull + *ms6.rbegin();

    // Group 2: element_access (16..23)
    case 16: return cs6.front() * 1000ull + cs6.back() * 10ull + cs6[2];
    case 17: return csd.front() * 1000ull + csd.back() * 10ull + csd[3];
    case 18: return cs6.at(0) * 1000ull + cs6.at(5) * 10ull + csd.at(4);
    case 19: {
      ms6.front() = 101u;
      ms6.back() = 106u;
      ms6[2] = 103u;
      return raw[0] * 1000000ull + raw[2] * 1000ull + raw[5];
    }
    case 20: {
      msd.at(1) = 202u;
      msd.at(4) = 205u;
      return raw[1] * 1000ull + raw[4];
    }
    case 21: return (cuda::std::data(cs6) == craw ? 1ull : 0ull) +
                    cuda::std::size(cs6) * 10ull +
                    static_cast<uint64_t>(cuda::std::ssize(csd)) * 100ull;
    case 22: return (cuda::std::empty(cs6) ? 1ull : 0ull) + (cuda::std::empty(cz0) ? 2ull : 0ull) +
                    (cuda::std::empty(czd) ? 4ull : 0ull);
    case 23: {
      const cuda::std::array<uint32_t, 4> a{7u, 14u, 21u, 28u};
      cuda::std::span<const uint32_t, 4> sa{a};
      return sa.front() * 1000ull + sa.at(2) * 10ull + sa.back();
    }

    // Group 3: empty_spans (24..31)
    case 24: return (z0.begin() == z0.end() ? 1ull : 0ull) + (z0.rbegin() == z0.rend() ? 2ull : 0ull);
    case 25: return (cz0.begin() == cz0.end() ? 1ull : 0ull) + (cz0.rbegin() == cz0.rend() ? 2ull : 0ull);
    case 26: return (zd.begin() == zd.end() ? 1ull : 0ull) + (zd.rbegin() == zd.rend() ? 2ull : 0ull);
    case 27: return (czd.begin() == czd.end() ? 1ull : 0ull) + (czd.rbegin() == czd.rend() ? 2ull : 0ull) +
                    (czd.data() == craw + 3 ? 4ull : 0ull);
    case 28: {
      uint64_t cnt = 0;
      for (uint32_t v : cz0) cnt += v + 1u;
      for (uint32_t v : czd) cnt += v + 1u;
      return cnt;
    }
    case 29: {
      uint64_t cnt = 0;
      for (auto it = cz0.rbegin(); it != cz0.rend(); ++it) cnt += *it + 1u;
      for (auto it = czd.rbegin(); it != czd.rend(); ++it) cnt += *it + 1u;
      return cnt;
    }
    case 30: return static_cast<uint64_t>(cz0.end() - cz0.begin()) +
                    static_cast<uint64_t>(czd.end() - czd.begin()) +
                    static_cast<uint64_t>(czd.rend() - czd.rbegin()) + 9ull;
    case 31: return cz0.size() + cz0.size_bytes() + czd.size() + czd.size_bytes() +
                    (cz0.empty() && czd.empty() ? 1ull : 0ull);
  }
  return 0;
}

}  // namespace libcudacxx_span_iter_cases
