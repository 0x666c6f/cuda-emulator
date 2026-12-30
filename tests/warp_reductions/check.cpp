// SPDX-License-Identifier: Apache-2.0
// The nine declarations of the six __reduce_*_sync.
//   check values     the words of every lane, for check.py, which works them out by itself
//   check cases      calls that have to stop, groups that have to meet, and what orders memory
#define CUDA_EMU_ENABLE_REDUCE_SYNC
#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_ALL_SYNC
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

#include <string>
#include <type_traits>
#include <vector>

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define LANE (T % 32)
constexpr uint32_t kAll = 0xFFFFFFFFu, kCases = 2048, kOps = 9, kAbsent = 0xA5A5A5A5u;
alignas(128) uint8_t region[8192];
#define S32 ((uint32_t*)region)
volatile uint32_t sink;

uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Words of a lane: random ones, edges of int and unsigned, small ones of both signs, or one word for the whole warp.
uint32_t word(uint32_t c, uint32_t warp, uint32_t lane) {
  const uint32_t edges[] = {0, 1, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF, 0xFFFFFFFE, 0x55555555};
  const uint64_t r = mixed(uint64_t(c) << 16 | warp << 8 | lane);
  switch (c / 8 % 4) {
    case 0: return uint32_t(r);
    case 1: return edges[r % 8];
    case 2: return uint32_t(r % 7) - 3u;
    default: return uint32_t(mixed(c));
  }
}
// The group that a lane reduces with, or 0 if it takes no part: the warp; two halves of any lanes; four groups; each lane alone; one group with the others absent;
// the lane named by the case, as the only one absent; and neighbours.
uint32_t group(uint32_t c, uint32_t warp, uint32_t lane) {
  const uint64_t r = mixed(0x100000000ull + c * 4 + warp);
  const uint32_t half = uint32_t(r), other = uint32_t(r >> 32), bit = 1u << lane;
  switch (c % 8) {
    case 0: return kAll;
    case 1: return half & bit ? half : ~half;
    case 2: return (half & bit ? half : ~half) & (other & bit ? other : ~other);
    case 3: return bit;
    case 4: return half & bit ? half : 0u;
    case 5: return lane == c / 8 % 32 ? 0u : ~(1u << c / 8 % 32);
    case 6: return 3u << (lane & ~1u);
    default: return lane < 16 ? 0x0000FFFFu : 0xFFFF0000u;
  }
}

std::vector<uint32_t> answers;
void k_values() {
  for (uint32_t c = 0; c < kCases; c++) {
    const uint32_t warp = T / 32, v = word(c, warp, LANE), m = group(c, warp, LANE);
    uint32_t r[kOps];
    for (uint32_t& x : r) x = kAbsent;
    if (m) {
      r[0] = __reduce_add_sync(m, v);
      const auto s = __reduce_add_sync(m, int(v));
      static_assert(std::is_same_v<decltype(s), const int> && std::is_same_v<decltype(__reduce_add_sync(m, v)), unsigned>);
      r[1] = uint32_t(s);
      r[2] = __reduce_min_sync(m, v);
      r[3] = uint32_t(__reduce_min_sync(m, int(v)));
      r[4] = __reduce_max_sync(m, v);
      r[5] = uint32_t(__reduce_max_sync(m, int(v)));
      r[6] = __reduce_and_sync(m, v);
      r[7] = __reduce_or_sync(m, v);
      r[8] = __reduce_xor_sync(m, v);
    }
    for (uint32_t i = 0; i < kOps; i++) answers[(c * kOps + i) * 64 + T] = r[i];
    if (c % 97 == 0) __syncthreads();
  }
}

void same(uint32_t got, uint32_t want) {
  if (got != want) emu::stop("another value");
}
struct Case {
  const char* name;
  const char* error;
  void (*kernel)();
};
const char kGone[] = "a lane in the mask of a vote, shuffle, reduction or match does not take part in it", kOther[] = "the lanes in the mask of a vote, shuffle, reduction or match are at different instructions";
const char kMask[] = "the lanes of a vote, shuffle, reduction or match disagree on the mask", kSelf[] = "the mask of a reduction does not have the calling lane";
const Case kStops[] = {
    {"a mask of no lane", kSelf, [] { __reduce_add_sync(0u, 1u); }},
    {"a mask without the caller", kSelf, [] { __reduce_or_sync(LANE == 9 ? ~(1u << 9) : kAll, 1u); }},
    {"a lane at the block barrier", kGone, [] { if (T == 3) __syncthreads(); else __reduce_xor_sync(kAll, 1u); __syncthreads(); }},
    {"another operation", kOther, [] { if (LANE < 16) __reduce_add_sync(kAll, 1u); else __reduce_xor_sync(kAll, 1u); }},
    {"the same operation on int", kOther, [] { if (LANE < 16) __reduce_max_sync(kAll, 1u); else __reduce_max_sync(kAll, 1); }},
    {"the same sum on int", kOther, [] { if (LANE < 16) __reduce_add_sync(kAll, 1u); else __reduce_add_sync(kAll, 1); }},
    {"a shuffle", kOther, [] { if (LANE == 30) __shfl_xor_sync(kAll, 1u, 1); else __reduce_add_sync(kAll, 1u); }},
    {"a vote", kOther, [] { if (LANE == 2) __any_sync(kAll, 1); else __reduce_add_sync(kAll, 1u); }},
    {"a __syncwarp", kOther, [] { if (LANE == 2) __syncwarp(); else __reduce_add_sync(kAll, 1u); }},
    {"a __syncwarp of the lanes outside the mask", "__syncwarp named lane did not reach the barrier", [] { if (LANE < 4) __reduce_add_sync(15u, 1u); else __syncwarp(); }},
    {"masks in a circle", kMask, [] { const uint32_t m[] = {3, 6, 5}; if (LANE < 3) __reduce_and_sync(m[LANE], 1u); }},
};
const Case kMeets[] = {
    {"a lane that has ended", nullptr, [] { if (LANE != 5) same(__reduce_add_sync(kAll, LANE), 491); }},
    {"a lane that has ended, of a part", nullptr, [] { if (LANE && LANE < 8) same(uint32_t(__reduce_min_sync(0xFFu, int(LANE))), 1); }},
    {"all but one have ended", nullptr, [] { if (LANE == 31) same(__reduce_max_sync(kAll, 7u), 7); }},
    // The upper lanes are complete by their mask, go on and end. The lower ones wait for them, and go on without them.
    {"other masks", nullptr, [] { same(__reduce_or_sync(LANE < 16 ? kAll : 0xFFFF0000u, 1u << LANE), LANE < 16 ? 0xFFFFu : 0xFFFF0000u); }},
    {"a vote of the lanes outside the mask, which end", nullptr, [] { if (LANE < 4) same(__reduce_add_sync(15u, 1u), 4); else same(uint32_t(__all_sync(kAll, 1)), 1); }},
    {"one call fewer", nullptr, [] { for (uint32_t i = 0; i < (LANE == 7 ? 2u : 3u); i++) same(__reduce_add_sync(kAll, 1u), i < 2 ? 32 : 31); }},
    {"at two places", nullptr, [] { uint32_t r; if (LANE < 16) r = __reduce_add_sync(kAll, LANE); else r = __reduce_add_sync(kAll, LANE); same(r, 496); }},
    {"two operations of two groups", nullptr, [] { if (LANE < 16) same(__reduce_add_sync(0xFFFFu, LANE), 120); else same(uint32_t(__reduce_max_sync(0xFFFF0000u, int(LANE))), 31); }},
    {"a chain of groups with a lane in common", nullptr, [] {
      if (LANE > 2) return;
      uint32_t v = LANE + 1;
      if (LANE < 2) v = __reduce_add_sync(3u, v);
      if (LANE) v = __reduce_add_sync(6u, v);
      same(v, LANE ? 6 : 3);
    }},
    {"a part, and lanes that have ended", nullptr, [] { if (LANE % 2) same(__reduce_add_sync(0xAAAAAAAAu, LANE), 256); }},
    {"a part, and lanes at the block barrier", nullptr, [] { if (LANE < 4) same(__reduce_or_sync(15u, 1u << LANE), 15); __syncthreads(); }},
    {"a part, and lanes at __syncwarp", nullptr, [] { if (LANE < 4) same(__reduce_or_sync(15u, 1u << LANE), 15); else __syncwarp(~15u); __syncwarp(); }},
    {"another number of calls in each group", nullptr, [] { const uint32_t low = LANE < 8; for (uint32_t i = 0; i < (low ? 9u : 2u); i++) same(__reduce_add_sync(low ? 0xFFu : ~0xFFu, i), low ? 8 * i : 24 * i); }},
    {"then a shuffle of the warp", nullptr, [] { const uint32_t v = __reduce_xor_sync(LANE < 5 ? 31u : ~31u, 1u << LANE); same(__shfl_xor_sync(kAll, v, 31), LANE > 26 ? 31u : ~31u); }},
};
// Lane 0 writes and lane 1 reads. The lanes have met between, but a reduction orders no memory.
#ifdef CUDA_EMU_SHARED_RACES
const char* const kRace = "a data race in shared memory";
#else
const char* const kRace = nullptr;
#endif
const Case kOrders[] = {
    {"a reduction between a write and a read", kRace, [] { if (!T) S32[0] = 7; __reduce_add_sync(kAll, 1u); if (T == 1) sink = S32[0]; }},
    {"one of a part", kRace, [] { if (!T) S32[0] = 7; if (LANE < 2) __reduce_add_sync(3u, 1u); if (T == 1) sink = S32[0]; }},
    {"and a __syncwarp before it", nullptr, [] { if (!T) S32[0] = 7; __syncwarp(); __reduce_add_sync(kAll, 1u); if (T == 1) sink = S32[0]; }},
    {"and a __syncwarp behind it", nullptr, [] { if (!T) S32[0] = 7; __reduce_add_sync(kAll, 1u); __syncwarp(); if (T == 1) sink = S32[0]; }},
};
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  emu::shared_region(region, sizeof region);
  if (mode == "values") {
    answers.assign(size_t(kCases) * kOps * 64, 0);
    emu::B.rng = argc > 2 ? strtoull(argv[2], nullptr, 10) : 1;
    emu::run_grid(1, 64, 0, k_values);
    return fwrite(answers.data(), 4, answers.size(), stdout) != answers.size();
  }
  if (mode != "cases") return 2;
  for (const char* order : {"legacy", "ascending", "descending", "interleaved:3"}) {
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    const auto all = [&](const auto& cases) {
      for (const Case& c : cases) one(std::string(c.name) + ", " + order, c.error, [&] { emu::run_grid(2, 64, 128, c.kernel); });
    };
    all(kStops), all(kMeets), all(kOrders);
  }
  one("on the host", "a reduction outside a running lane", [] { __reduce_add_sync(kAll, 1u); });
  one("on the host, with a wrong mask", "a reduction outside a running lane", [] { __reduce_min_sync(0u, 1); });
  one("on the host, behind a launch", "a reduction outside a running lane", [] { emu::run_grid(1, 32, 0, [] {}); __reduce_and_sync(kAll, 1u); });
  one("in a callback of the scheduler", "a reduction outside a running lane", [] {
    emu::run_grid(1, 32, 0, [] { emu::warp_op([](emu::Lane* const*) { emu::B.cur = nullptr; __reduce_or_sync(kAll, 1u); }, nullptr, 0); });
  });
  return told();
}
