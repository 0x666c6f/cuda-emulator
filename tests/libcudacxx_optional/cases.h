// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/optional> compile-signature checks, wrong-signature controls,
// and 32 engagement/lifetime cases (construction, reset, emplace, observers, monadic ops).
#pragma once

#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

namespace libcudacxx_optional_cases {

struct Counters {
  uint32_t ctors = 0;
  uint32_t copy_ctors = 0;
  uint32_t move_ctors = 0;
  uint32_t copy_assigns = 0;
  uint32_t move_assigns = 0;
  uint32_t dtors = 0;
  int32_t live = 0;
  uint32_t last_destroyed = 0;
};

struct Tracked {
  Counters* c;
  uint32_t v;

  Tracked(Counters* ctr, uint32_t val) noexcept : c(ctr), v(val) {
    ++c->ctors;
    ++c->live;
  }
  Tracked(Counters* ctr, uint32_t a, uint32_t b) noexcept : c(ctr), v(a * 10u + b) {
    ++c->ctors;
    ++c->live;
  }
  Tracked(const Tracked& o) noexcept : c(o.c), v(o.v) {
    ++c->copy_ctors;
    ++c->live;
  }
  Tracked(Tracked&& o) noexcept : c(o.c), v(o.v) {
    o.v = 999u;
    ++c->move_ctors;
    ++c->live;
  }
  Tracked& operator=(const Tracked& o) noexcept {
    c = o.c;
    v = o.v;
    ++c->copy_assigns;
    return *this;
  }
  Tracked& operator=(Tracked&& o) noexcept {
    c = o.c;
    v = o.v;
    o.v = 998u;
    ++c->move_assigns;
    return *this;
  }
  ~Tracked() noexcept {
    ++c->dtors;
    --c->live;
    c->last_destroyed = v;
  }
};

using OptI = cuda::std::optional<uint32_t>;
using OptT = cuda::std::optional<Tracked>;

// Compile-time signature checks (observers across cv/ref value categories, noexcept, reset, emplace):
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<OptI&>()), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<const OptI&>()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<OptI&&>()), uint32_t&&>);
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<const OptI&&>()), const uint32_t&&>);
static_assert(noexcept(*cuda::std::declval<OptI&>()));
static_assert(noexcept(*cuda::std::declval<const OptI&>()));

static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptI&>().value()), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptI&>().value()), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptI&&>().value()), uint32_t&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptI&&>().value()), const uint32_t&&>);

static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptT&>().operator->()), Tracked*>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptT&>().operator->()), const Tracked*>);
static_assert(noexcept(cuda::std::declval<const OptT&>().has_value()));
static_assert(noexcept(static_cast<bool>(cuda::std::declval<const OptT&>())));
static_assert(noexcept(cuda::std::declval<OptT&>().reset()));
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptT&>().emplace(
                  cuda::std::declval<Counters*>(), 1u, 2u)), Tracked&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::make_optional<uint32_t>(7u)), OptI>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptI&>().value_or(0u)), uint32_t>);

// Compile-time wrong-signature controls:
#ifdef CUDA_EMU_OPT_FAULT_CONST_DEREF
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<const OptI&>()), uint32_t&>,
              "const optional::operator* must not return mutable ref");
#endif

#ifdef CUDA_EMU_OPT_FAULT_RVAL_DEREF
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<OptI&&>()), uint32_t&>,
              "rvalue optional::operator* must return rvalue ref");
#endif

#ifdef CUDA_EMU_OPT_FAULT_NULLOPT_BOOL
static_assert(cuda::std::is_convertible_v<cuda::std::nullopt_t, bool>,
              "nullopt_t must not be convertible to bool");
#endif

template <typename T> constexpr uint64_t ref_tag(T&) noexcept { return 1ull; }
template <typename T> constexpr uint64_t ref_tag(const T&) noexcept { return 2ull; }
template <typename T> constexpr uint64_t ref_tag(T&&) noexcept { return 3ull; }
template <typename T> constexpr uint64_t ref_tag(const T&&) noexcept { return 4ull; }

struct DoubleVal {
  constexpr uint32_t operator()(uint32_t x) const noexcept { return x * 2u + 1u; }
};

struct EvenHalf {
  constexpr OptI operator()(uint32_t x) const noexcept {
    return (x % 2u == 0u) ? OptI{x / 2u} : cuda::std::nullopt;
  }
};

struct Fallback99 {
  constexpr OptI operator()() const noexcept { return OptI{99u}; }
};

constexpr int kTotalWords = 32;

inline uint64_t eval_case(int idx) noexcept {
  Counters c{};

  switch (idx) {
    // Group 0: construction (0..7)
    case 0: {
      OptT o;
      return (o.has_value() ? 1ull : 0ull) + c.ctors * 10ull + c.live * 100ull;
    }
    case 1: {
      OptT o(cuda::std::nullopt);
      return (static_cast<bool>(o) ? 1ull : 0ull) + c.ctors * 10ull + c.dtors * 100ull;
    }
    case 2: {
      OptT o(cuda::std::in_place, &c, 4u, 7u);
      return o->v * 1000ull + c.ctors * 100ull + c.move_ctors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 3: {
      auto o = cuda::std::make_optional<Tracked>(&c, 6u, 3u);
      return o->v * 1000ull + c.ctors * 100ull + c.copy_ctors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 4: {
      Tracked src(&c, 52u);
      OptT o(src);
      return o->v * 1000ull + c.ctors * 100ull + c.copy_ctors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 5: {
      Tracked src(&c, 64u);
      OptT o(cuda::std::move(src));
      return o->v * 1000ull + src.v + c.move_ctors * 100000ull;
    }
    case 6: {
      OptT a(cuda::std::in_place, &c, 31u);
      OptT b(a);
      return b->v * 1000ull + c.copy_ctors * 100ull + static_cast<uint64_t>(c.live);
    }
    case 7: {
      OptT a(cuda::std::in_place, &c, 45u);
      OptT b(cuda::std::move(a));
      return b->v * 10000ull + (a.has_value() ? 1000ull : 0ull) + a->v;
    }

    // Group 1: reset_and_lifetime (8..15)
    case 8: {
      OptT o(cuda::std::in_place, &c, 73u);
#ifndef CUDA_EMU_OPT_FAULT_MISSED_DTOR
      o.reset();
#endif
      return (o.has_value() ? 100000ull : 0ull) + c.dtors * 10000ull +
             static_cast<uint64_t>(c.live) * 1000ull + c.last_destroyed;
    }
    case 9: {
      OptT o;
      o.reset();
      return (o.has_value() ? 100ull : 0ull) + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 10: {
      OptT o(cuda::std::in_place, &c, 81u);
      o = cuda::std::nullopt;
      return (o.has_value() ? 10000ull : 0ull) + c.dtors * 1000ull + c.last_destroyed;
    }
    case 11: {
      {
        OptT o(cuda::std::in_place, &c, 92u);
        (void)o;
      }
      return c.dtors * 1000ull + static_cast<uint64_t>(c.live) * 100ull + c.last_destroyed;
    }
    case 12: {
      {
        OptT o;
        (void)o;
      }
      return c.dtors * 100ull + c.ctors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 13: {
      OptT a(cuda::std::in_place, &c, 11u);
      OptT b(cuda::std::in_place, &c, 22u);
      a = b;
      return a->v * 1000ull + c.copy_assigns * 100ull + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 14: {
      OptT a(cuda::std::in_place, &c, 13u);
      OptT b(cuda::std::in_place, &c, 29u);
      a = cuda::std::move(b);
      return a->v * 10000ull + c.move_assigns * 1000ull + b->v;
    }
    case 15: {
      OptT a(cuda::std::in_place, &c, 67u);
      OptT empty;
      a = empty;
      return (a.has_value() ? 10000ull : 0ull) + c.dtors * 1000ull + c.last_destroyed;
    }

    // Group 2: emplace_and_swap (16..23)
    case 16: {
      OptT o;
      Tracked& ref = o.emplace(&c, 5u, 8u);
      return ref.v * 1000ull + c.ctors * 100ull + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 17: {
      OptT o(cuda::std::in_place, &c, 19u);
      Tracked& ref = o.emplace(&c, 8u, 4u);
      return ref.v * 10000ull + c.dtors * 1000ull + c.last_destroyed * 10ull + static_cast<uint64_t>(c.live);
    }
    case 18: {
      OptT o(cuda::std::in_place, &c, 21u);
      o.emplace(&c, 32u).v += 5u;
      return o->v * 1000ull + c.last_destroyed;
    }
    case 19: {
      OptT a(cuda::std::in_place, &c, 14u);
      OptT b(cuda::std::in_place, &c, 28u);
      a.swap(b);
      return a->v * 1000ull + b->v * 10ull + static_cast<uint64_t>(c.live);
    }
    case 20: {
      OptT a(cuda::std::in_place, &c, 36u);
      OptT b;
      a.swap(b);
      return (a.has_value() ? 10000ull : 0ull) + (b.has_value() ? 1000ull : 0ull) + b->v * 10ull + c.dtors;
    }
    case 21: {
      OptT a;
      OptT b;
      a.swap(b);
      return (a.has_value() || b.has_value() ? 100ull : 0ull) + c.ctors * 10ull + c.dtors;
    }
    case 22: {
      constexpr OptI co{42u};
      constexpr OptI ce{cuda::std::nullopt};
      return (*co) * 10ull + (ce.has_value() ? 1ull : 0ull);
    }
    case 23: {
      OptI o;
      o.emplace(77u);
      o.reset();
      o.emplace(88u);
      return *o;
    }

    // Group 3: observers_and_monadic (24..31)
    case 24: {
      OptI mo{15u};
      const OptI co{16u};
      return ref_tag(*mo) * 1000ull + ref_tag(*co) * 100ull +
             ref_tag(*cuda::std::move(mo)) * 10ull + ref_tag(*cuda::std::move(co));
    }
    case 25: {
      OptI mo{25u};
      const OptI co{26u};
      return ref_tag(mo.value()) * 1000ull + ref_tag(co.value()) * 100ull +
             ref_tag(cuda::std::move(mo).value()) * 10ull + ref_tag(cuda::std::move(co).value());
    }
    case 26: {
      OptT mo(cuda::std::in_place, &c, 33u);
      mo->v += 4u;
      const OptT& cr = mo;
      return cr->v;
    }
    case 27: {
      const OptI engaged{55u};
      const OptI empty{cuda::std::nullopt};
      return engaged.value_or(9u) * 1000ull + empty.value_or(9u) * 10ull + OptI{}.value_or(7u);
    }
    case 28: {
      const OptI a{10u}, b{20u}, e{cuda::std::nullopt};
      uint64_t bits = 0;
      if (e == cuda::std::nullopt) bits |= 1ull << 0;
      if (a != cuda::std::nullopt) bits |= 1ull << 1;
      if (e < a)                   bits |= 1ull << 2;
      if (a < b)                   bits |= 1ull << 3;
      if (a == 10u)                bits |= 1ull << 4;
      if (b > 15u)                 bits |= 1ull << 5;
      return bits;
    }
    case 29: {
      const OptI a{12u}, e{};
      return a.transform(DoubleVal{}).value_or(0u) * 100ull + e.transform(DoubleVal{}).value_or(7u);
    }
    case 30: {
      const OptI even{18u}, odd{17u};
      return even.and_then(EvenHalf{}).value_or(0u) * 100ull + odd.and_then(EvenHalf{}).value_or(5u);
    }
    case 31: {
      const OptI a{44u}, e{};
      return a.or_else(Fallback99{}).value_or(0u) * 100ull + e.or_else(Fallback99{}).value_or(0u);
    }
  }
  return 0;
}

}  // namespace libcudacxx_optional_cases
