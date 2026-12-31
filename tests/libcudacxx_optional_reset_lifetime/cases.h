// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/optional> reset() lifetime replay cases:
// distinguishes one destruction of an engaged nontrivial value on first reset()
// from a no-op second reset() of an empty optional, with exact destructor counts and controls.
#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef __CUDACC__
#define CUDA_EMU_OPTRST_HD __host__ __device__
#else
#define CUDA_EMU_OPTRST_HD
#endif

namespace optional_reset_lifetime_checks {

struct Log {
  uint32_t ctors = 0;
  uint32_t dtors = 0;
  int32_t live = 0;
  uint64_t dtor_seq = 0;
};

struct Tracked {
  Log* log;
  uint32_t id;

  CUDA_EMU_OPTRST_HD explicit Tracked(Log* l, uint32_t i) noexcept : log(l), id(i) {
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTRST_HD Tracked(const Tracked& o) noexcept : log(o.log), id(o.id) {
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTRST_HD Tracked(Tracked&& o) noexcept : log(o.log), id(o.id) {
    o.id = 99u;
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTRST_HD Tracked& operator=(const Tracked& o) noexcept {
    log = o.log;
    id = o.id;
    return *this;
  }
  CUDA_EMU_OPTRST_HD Tracked& operator=(Tracked&& o) noexcept {
    log = o.log;
    id = o.id;
    o.id = 99u;
    return *this;
  }
  CUDA_EMU_OPTRST_HD ~Tracked() noexcept {
    if (log) {
      ++log->dtors;
      --log->live;
      log->dtor_seq = log->dtor_seq * 100ull + static_cast<uint64_t>(id);
    }
  }
};

struct MoveOnlyTracked {
  Log* log;
  uint32_t id;

  CUDA_EMU_OPTRST_HD explicit MoveOnlyTracked(Log* l, uint32_t i) noexcept : log(l), id(i) {
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  MoveOnlyTracked(const MoveOnlyTracked&) = delete;
  MoveOnlyTracked& operator=(const MoveOnlyTracked&) = delete;
  CUDA_EMU_OPTRST_HD MoveOnlyTracked(MoveOnlyTracked&& o) noexcept : log(o.log), id(o.id) {
    o.id = 98u;
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTRST_HD MoveOnlyTracked& operator=(MoveOnlyTracked&& o) noexcept {
    log = o.log;
    id = o.id;
    o.id = 98u;
    return *this;
  }
  CUDA_EMU_OPTRST_HD ~MoveOnlyTracked() noexcept {
    if (log) {
      ++log->dtors;
      --log->live;
      log->dtor_seq = log->dtor_seq * 100ull + static_cast<uint64_t>(id);
    }
  }
};

using OptT = cuda::std::optional<Tracked>;
using OptM = cuda::std::optional<MoveOnlyTracked>;
using OptNested = cuda::std::optional<OptT>;

// 1. Exact nontrivial destructor & reset() signature traits:
static_assert(!cuda::std::is_trivially_destructible_v<Tracked>);
static_assert(!cuda::std::is_trivially_destructible_v<OptT>);
static_assert(!cuda::std::is_trivially_destructible_v<OptM>);
static_assert(!cuda::std::is_trivially_destructible_v<OptNested>);
static_assert(cuda::std::is_trivially_destructible_v<cuda::std::optional<int32_t>>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptT&>().reset()), void>);
static_assert(noexcept(cuda::std::declval<OptT&>().reset()));
static_assert(noexcept(cuda::std::declval<OptM&>().reset()));
static_assert(noexcept(cuda::std::declval<OptT&>() = cuda::std::nullopt));

// 2. Negative compile-time controls:
#ifdef CUDA_EMU_OPTRST_FAULT_CONST
CUDA_EMU_OPTRST_HD inline void bad_reset_const(const OptT& o) { o.reset(); }
#endif

#ifdef CUDA_EMU_OPTRST_FAULT_ARG
CUDA_EMU_OPTRST_HD inline void bad_reset_arg(OptT& o) { o.reset(cuda::std::nullopt); }
#endif

#ifdef CUDA_EMU_OPTRST_FAULT_NONVOID
CUDA_EMU_OPTRST_HD inline bool bad_reset_nonvoid(OptT& o) { return o.reset(); }
#endif

CUDA_EMU_OPTRST_HD inline uint64_t pack3(uint32_t d1, uint32_t d2, uint32_t d3, uint32_t live_end, uint32_t eng_end) noexcept {
  return static_cast<uint64_t>(d1) * 10000ull + static_cast<uint64_t>(d2) * 1000ull +
         static_cast<uint64_t>(d3) * 100ull + static_cast<uint64_t>(live_end) * 10ull + static_cast<uint64_t>(eng_end);
}

CUDA_EMU_OPTRST_HD inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: first_vs_second_reset (0..7)
    case 0: {
      Log log{};
      uint32_t d1 = 0, d2 = 0, eng2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 11u};
#ifndef CUDA_EMU_OPTRST_FAULT_MISSED_DTOR
        o.reset();  // 1st reset: must destroy Tracked{11} once
#endif
        d1 = log.dtors;
        o.reset();  // 2nd reset: empty -> no-op (or under fault, triggers the missed 1st destruction)
        d2 = log.dtors;
        eng2 = o.has_value() ? 1u : 0u;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), eng2);
    }
    case 1: {
      Log log{};
      uint32_t d1 = 0, d2 = 0, d3 = 0;
      {
        OptT o{cuda::std::in_place, &log, 22u};
        o.reset();
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
        o.reset();
        d3 = log.dtors;
      }
      return pack3(d1, d2, d3, log.dtors, static_cast<uint32_t>(log.live));
    }
    case 2: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{};
        o.reset();
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, log.ctors, static_cast<uint32_t>(log.live));
    }
    case 3: {
      Log log{};
      {
        OptT o{cuda::std::nullopt};
        o.reset();
        o.reset();
      }
      return static_cast<uint64_t>(log.dtors) * 100ull + log.ctors * 10ull + static_cast<uint64_t>(log.live);
    }
    case 4: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 33u};
        o = cuda::std::nullopt;
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
        o = cuda::std::nullopt;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 5: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 44u};
        o.reset();
        d1 = log.dtors;
        o = cuda::std::nullopt;
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 6: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 55u};
        o = OptT{};
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 7: {
      Log l_no_reset{}, l_with_reset{};
      {
        OptT a{cuda::std::in_place, &l_no_reset, 61u};
        OptT b{cuda::std::in_place, &l_with_reset, 62u};
        b.reset();
      }
      return static_cast<uint64_t>(l_no_reset.dtors) * 1000ull + static_cast<uint64_t>(l_with_reset.dtors) * 100ull +
             static_cast<uint64_t>(l_no_reset.live) * 10ull + static_cast<uint64_t>(l_with_reset.live);
    }

    // Group 1: reengage_emplace_and_reset_cycles (8..15)
    case 8: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 1u};
        o.reset();
        d1 = log.dtors;
        o.emplace(&log, 2u);
        o.reset();
        o.reset();
        d2 = log.dtors;
        o.emplace(&log, 3u);
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), log.ctors);
    }
    case 9: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 9u};
        o.emplace(&log, 10u);
        d1 = log.dtors;
        o.reset();
        o.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), static_cast<uint32_t>(log.dtor_seq));
    }
    case 10: {
      Log log{};
      {
        OptT o{};
        o.reset();
        o.emplace(&log, 7u);
        o.reset();
        o.reset();
      }
      return static_cast<uint64_t>(log.dtors) * 1000ull + log.dtor_seq * 10ull + static_cast<uint64_t>(log.live);
    }
    case 11: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT arr[4] = {
            OptT{cuda::std::in_place, &log, 1u},
            OptT{},
            OptT{cuda::std::in_place, &log, 2u},
            OptT{},
        };
        for (int i = 0; i < 4; ++i) arr[i].reset();
        d1 = log.dtors;
        for (int i = 0; i < 4; ++i) arr[i].reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 12: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptM o{cuda::std::in_place, &log, 12u};
        o.reset();
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
        o.emplace(&log, 13u);
        o.reset();
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 13: {
      Log log{};
      {
        OptM o{};
        o.reset();
        o.reset();
      }
      return static_cast<uint64_t>(log.dtors) * 100ull + log.ctors * 10ull + static_cast<uint64_t>(log.live);
    }
    case 14: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptM o{cuda::std::in_place, &log, 14u};
        o = cuda::std::nullopt;
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 15: {
      Log log{};
      {
        OptT o{cuda::std::in_place, &log, 15u};
        for (int k = 0; k < 5; ++k) o.reset();
      }
      return static_cast<uint64_t>(log.dtors) * 1000ull + log.dtor_seq * 10ull + static_cast<uint64_t>(log.live);
    }

    // Group 2: move_copy_and_swap_with_reset (16..23)
    case 16: {
      Log log{};
      uint32_t da1 = 0, da2 = 0, db1 = 0;
      {
        OptT a{cuda::std::in_place, &log, 16u};
        OptT b{cuda::std::move(a)};
        a.reset();
        da1 = log.dtors;
        a.reset();
        da2 = log.dtors;
        b.reset();
        db1 = log.dtors;
        b.reset();
      }
      return pack3(da1, da2, db1, log.dtors, static_cast<uint32_t>(log.live));
    }
    case 17: {
      Log log{};
      uint32_t d1 = 0, d2 = 0, b_id = 0;
      {
        OptT a{cuda::std::in_place, &log, 17u};
        OptT b{a};
        a.reset();
        d1 = log.dtors;
        a.reset();
        d2 = log.dtors;
        b_id = b->id;
        b.reset();
      }
      return static_cast<uint64_t>(d1) * 100000ull + static_cast<uint64_t>(d2) * 10000ull +
             static_cast<uint64_t>(log.dtors) * 1000ull + b_id * 10ull + static_cast<uint64_t>(log.live);
    }
    case 18: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT a{cuda::std::in_place, &log, 18u};
        OptT b{};
        a.swap(b);
        a.reset();
        a.reset();
        d1 = log.dtors;
        b.reset();
        b.reset();
        d2 = log.dtors;
      }
      return static_cast<uint64_t>(d2 - d1) * 100ull + static_cast<uint64_t>(log.dtors - d2) * 10ull +
             static_cast<uint64_t>(log.live);
    }
    case 19: {
      Log log{};
      uint32_t d1 = 0, d2 = 0, d3 = 0;
      {
        OptNested n{cuda::std::in_place, cuda::std::in_place, &log, 19u};
        n->reset();
        d1 = log.dtors;
        n->reset();
        d2 = log.dtors;
        n.reset();
        d3 = log.dtors;
        n.reset();
      }
      return pack3(d1, d2, d3, log.dtors, static_cast<uint32_t>(log.live));
    }
    case 20: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptNested n{cuda::std::in_place, cuda::std::in_place, &log, 20u};
        n.reset();
        d1 = log.dtors;
        n.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 21: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptM a{cuda::std::in_place, &log, 21u};
        OptM b{cuda::std::move(a)};
        a.reset();
        a.reset();
        d1 = log.dtors;
        b.reset();
        b.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 22: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT a{cuda::std::in_place, &log, 22u};
        OptT b{cuda::std::in_place, &log, 23u};
        a = b;
        d1 = log.dtors;
        a.reset();
        a.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 23: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT a{cuda::std::in_place, &log, 24u};
        OptT empty{};
        a = empty;
        d1 = log.dtors;
        a.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }

    // Group 3: traits_destroyed_ids_and_order (24..31)
    case 24: {
      Log log{};
      {
        OptT o1{cuda::std::in_place, &log, 1u};
        OptT o2{cuda::std::in_place, &log, 2u};
        OptT o3{cuda::std::in_place, &log, 3u};
        o1.reset();
        o1.reset();
        o2.reset();
        o2.reset();
      }
      return log.dtor_seq * 100ull + log.dtors * 10ull + static_cast<uint64_t>(log.live);
    }
    case 25: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 0u};
        o.reset();
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 26: {
      Log log{};
      {
        OptT o{cuda::std::in_place, &log, 26u};
        o.reset();
        o.emplace(&log, 27u);
        o.reset();
        o.reset();
      }
      return log.dtor_seq * 100ull + log.dtors * 10ull + static_cast<uint64_t>(log.live);
    }
    case 27: {
      Log log{};
      {
        OptT o{cuda::std::in_place, &log, 28u};
        o.reset();
        bool b1 = o.has_value();
        o.reset();
        bool b2 = o.has_value();
        return (b1 ? 1000ull : 0ull) + (b2 ? 100ull : 0ull) + log.dtors * 10ull + static_cast<uint64_t>(log.live);
      }
    }
    case 28: {
      cuda::std::optional<int32_t> o{42};
      o.reset();
      bool b1 = o.has_value();
      o.reset();
      bool b2 = o.has_value();
      return (b1 ? 100ull : 0ull) + (b2 ? 10ull : 0ull) + static_cast<uint64_t>(o.value_or(7));
    }
    case 29: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{cuda::std::in_place, &log, 29u};
        o.reset();
        d1 = log.dtors;
        o = OptT{};
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 30: {
      Log log{};
      uint32_t d1 = 0, d2 = 0;
      {
        OptT o{};
        o = cuda::std::nullopt;
        d1 = log.dtors;
        o.reset();
        d2 = log.dtors;
      }
      return pack3(d1, d2, log.dtors, static_cast<uint32_t>(log.live), 0u);
    }
    case 31: {
      return (!cuda::std::is_trivially_destructible_v<OptT> ? 1000ull : 0ull) +
             (!cuda::std::is_trivially_destructible_v<OptM> ? 100ull : 0ull) +
             (cuda::std::is_trivially_destructible_v<cuda::std::optional<int32_t>> ? 10ull : 0ull) +
             (noexcept(cuda::std::declval<OptT&>().reset()) ? 1ull : 0ull);
    }
  }
  return 0;
}

}  // namespace optional_reset_lifetime_checks
