// SPDX-License-Identifier: Apache-2.0
// The 16 declarations of __match_any_sync and __match_all_sync.
//   check values     the words of every lane, for check.py, which works them out by itself
//   check cases      calls that have to stop, groups that have to meet, and what orders memory
#define CUDA_EMU_ENABLE_MATCH_SYNC
#define CUDA_EMU_ENABLE_ANY_SYNC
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
constexpr uint32_t kAll = 0xFFFFFFFFu, kCases = 1024, kOps = 24, kAbsent = 0xA5A5A5A5u;
alignas(128) uint8_t region[8192];
#define S32 ((uint32_t*)region)
volatile uint32_t sink;

uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Two words of a lane, from a few that differ in one of their halves, in the sign of a zero or in the bits of a NaN: one for all lanes, one for all but one lane, or drawn from two, four or eight.
uint64_t word(uint32_t c, uint32_t warp, uint32_t lane) {
  const uint64_t few[] = {0, 0x8000000080000000, 0x0000000080000000, 0x8000000000000000, 0x7FF800007FC00000, 0x7FF800017FC00001, 1, 0x100000000};
  const uint64_t r = mixed(uint64_t(c) << 16 | warp << 8 | lane), first = mixed(c) % 8;
  switch (c / 8 % 5) {
    case 0: return few[first];
    case 1: return few[(first + (lane == c / 40 % 32)) % 8];
    case 2: return few[(first + r % 2) % 8];
    case 3: return few[r % 4];
    default: return few[r % 8];
  }
}
// The group that a lane matches in, or 0 if it takes no part: the warp; two halves of any lanes; four groups; each lane alone; one group with the others absent;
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
template <class V>
void both(uint32_t m, uint64_t bits, uint32_t* r) {
  V v;
  memcpy(&v, &bits, sizeof v);  // the low word of 32-bit types
  static_assert(std::is_same_v<decltype(__match_any_sync(m, v)), unsigned>);
  r[0] = __match_any_sync(m, v);
  int pred = 7;
  r[1] = __match_all_sync(m, v, &pred);
  r[2] = uint32_t(pred);
}
void k_values() {
  for (uint32_t c = 0; c < kCases; c++) {
    const uint32_t warp = T / 32, m = group(c, warp, LANE);
    const uint64_t v = word(c, warp, LANE);
    uint32_t r[kOps];
    for (uint32_t& x : r) x = kAbsent;
    if (m) {
      both<unsigned>(m, v, r), both<int>(m, v, r + 3), both<float>(m, v, r + 6), both<unsigned long>(m, v, r + 9), both<long>(m, v, r + 12);
      both<unsigned long long>(m, v, r + 15), both<long long>(m, v, r + 18), both<double>(m, v, r + 21);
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
const char kMask[] = "the lanes of a vote, shuffle, reduction or match disagree on the mask", kSelf[] = "the mask of a match does not have the calling lane";
const Case kStops[] = {
    {"a mask of no lane", kSelf, [] { __match_any_sync(0u, 1u); }},
    {"a mask without the caller", kSelf, [] { int p; __match_all_sync(LANE == 9 ? ~(1u << 9) : kAll, 1.0, &p); }},
    {"a lane at the block barrier", kGone, [] { if (T == 3) __syncthreads(); else __match_any_sync(kAll, 1ll); __syncthreads(); }},
    {"any and all", kOther, [] { int p; if (LANE < 16) __match_any_sync(kAll, 1u); else __match_all_sync(kAll, 1u, &p); }},
    {"32 and 64 bits", kOther, [] { if (LANE < 16) __match_any_sync(kAll, 1u); else __match_any_sync(kAll, 1ull); }},
    {"a vote", kOther, [] { if (LANE == 2) __any_sync(kAll, 1); else __match_any_sync(kAll, 1u); }},
    {"a __syncwarp", kOther, [] { if (LANE == 2) __syncwarp(); else __match_any_sync(kAll, 1u); }},
    {"masks in a circle", kMask, [] { const uint32_t m[] = {3, 6, 5}; if (LANE < 3) __match_any_sync(m[LANE], 1u); }},
};
const Case kMeets[] = {
    {"a lane that has ended", nullptr, [] { if (LANE != 5) same(__match_any_sync(kAll, 1.0f), ~(1u << 5)); }},
    {"a lane that has ended, all", nullptr, [] { int p = 5; if (LANE != 31) same(__match_all_sync(kAll, 1.0f, &p), ~(1u << 31)), same(uint32_t(p), 1); }},
    {"int and unsigned", nullptr, [] { same(LANE < 16 ? __match_any_sync(kAll, -1) : __match_any_sync(kAll, 0xFFFFFFFFu), kAll); }},
    {"int and float", nullptr, [] { same(LANE < 16 ? __match_any_sync(kAll, 0x3F800000) : __match_any_sync(kAll, 1.0f), kAll); }},
    {"zeros of both signs", nullptr, [] { same(__match_any_sync(kAll, LANE % 2 ? -0.0f : 0.0f), LANE % 2 ? 0xAAAAAAAAu : 0x55555555u); }},
    {"a lane sorts itself into its group", nullptr, [] { const uint32_t m = __match_any_sync(kAll, LANE % 5); int p; same(__match_all_sync(m, LANE % 5, &p), m); same(uint32_t(p), 1); }},
    {"any of one group and all of another", nullptr, [] { int p = 5; if (LANE < 16) same(__match_any_sync(0xFFFFu, LANE / 8), LANE < 8 ? 0xFFu : 0xFF00u); else same(__match_all_sync(0xFFFF0000u, LANE / 24, &p), 0), same(uint32_t(p), 0); }},
    {"a part, and lanes that have ended", nullptr, [] { if (LANE % 2) same(__match_any_sync(0xAAAAAAAAu, 3.0), 0xAAAAAAAAu); }},
};
// Lane 0 writes and lane 1 reads. The lanes have met between, but a match orders no memory. Nor do two lanes have one `pred`.
#ifdef CUDA_EMU_SHARED_RACES
const char* const kRace = "a data race in shared memory";
#else
const char* const kRace = nullptr;
#endif
const Case kOrders[] = {
    {"a match between a write and a read", kRace, [] { if (!T) S32[0] = 7; __match_any_sync(kAll, 1u); if (T == 1) sink = S32[0]; }},
    {"one pred for two lanes", kRace, [] { if (LANE < 2) __match_all_sync(3u, 1u, (int*)S32 + T / 32); }},
    {"and a __syncwarp behind it", nullptr, [] { if (!T) S32[0] = 7; __match_any_sync(kAll, 1u); __syncwarp(); if (T == 1) sink = S32[0]; }},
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
  one("on the host", "a match outside a running lane", [] { __match_any_sync(kAll, 1u); });
  one("on the host, with a wrong mask", "a match outside a running lane", [] { __match_any_sync(0u, 1); });
  one("on the host, behind a launch", "a match outside a running lane", [] { emu::run_grid(1, 32, 0, [] {}); __match_any_sync(kAll, 1.0); });
  one("in a callback of the scheduler", "a match outside a running lane", [] {
    emu::run_grid(1, 32, 0, [] { emu::warp_op([](emu::Lane* const*) { emu::B.cur = nullptr; __match_any_sync(kAll, 1u); }, nullptr, 0); });
  });
  return told();
}
