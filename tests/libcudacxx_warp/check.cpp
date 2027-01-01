// SPDX-License-Identifier: Apache-2.0
// libcudacxx_warp values [SEED]   the answers of the emulator, from the same kernel as in device.cu
// libcudacxx_warp cases           calls that have to stop, calls that have to meet, and what orders memory
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
#include "api.h"
#include "../atomics_fence/cases.h"
#include "cases.h"

alignas(128) static uint8_t region[8192];
#define S32 ((uint32_t*)region)
static volatile uint32_t sink;

template <class Case_> static void run(const char* name) {
  const size_t n = size_t(Case_::count) * 32;
  std::vector<u64> out(n, 0x1111111111111111ull);
  emu::run_grid(kBlocks, 64, 0, [&] { kernel<Case_>(out.data()); });
  printf("%s %zu\n", name, n), fwrite(out.data(), 8, n, stdout);
}

struct Stop {
  const char* name;
  const char* error;
  void (*kernel)();
};
#define T threadIdx.x
#define LANE (T % 32)
constexpr u32 kAll = 0xFFFFFFFFu;
static const char kGone[] = "a lane in the mask of a vote, shuffle, reduction or match does not take part in it", kOther[] = "the lanes in the mask of a vote, shuffle, reduction or match are at different instructions";
static const char kUnlike[] = "the lanes of a warp shuffle disagree on its mode, width or offset", kOutside[] = "a warp shuffle reads a lane outside its mask", kMask[] = "the lanes of a vote, shuffle, reduction or match disagree on the mask", kNoSource[] = "a shuffle reads a lane that does not take part in it";
static void same(u64 got, u64 want) { if (got != want) emu::stop("another value"); }
static const Stop kStops[] = {
    {"a shuffle without the caller", "the mask of a warp shuffle does not have the calling lane", [] { (void)cd::warp_shuffle_idx(1, 0, LANE == 9 ? ~(1u << 9) : kAll); }},
    {"a match without the caller", "the mask of a warp match does not have the calling lane", [] { (void)cd::warp_match_any(1, cd::lane_mask(LANE == 9 ? ~(1u << 9) : kAll)); }},
    {"a match of bool without the caller", "the mask of a warp ballot does not have the calling lane", [] { (void)cd::warp_match_all(true, cd::lane_mask(2)); }},
    {"a source outside the mask", kOutside, [] { if (LANE != 3) (void)cd::warp_shuffle_down(1, 1, ~8u); }},
    {"an index outside the mask", kOutside, [] { if (LANE < 8) (void)cd::warp_shuffle_idx(1, 9, 0xFFu); }},
    {"two offsets", kUnlike, [] { (void)cd::warp_shuffle_up(1, LANE == 30 ? 2 : 1); }},
    {"two offsets over some lanes", kUnlike, [] { if (LANE < 8) (void)cd::warp_shuffle_xor(1, LANE == 3 ? 2 : 1, 0xFFu); }},
    {"two widths", kUnlike, [] { if (LANE < 16) (void)cd::warp_shuffle_idx<16>(1, 0); else (void)cd::warp_shuffle_idx<8>(1, 0); }},
    {"two modes", kUnlike, [] { if (LANE < 16) (void)cd::warp_shuffle_up(1, 0); else (void)cd::warp_shuffle_down(1, 0); }},
    {"two sizes", kNoSource, [] { if (LANE < 16) (void)cd::warp_shuffle_idx(1, 0); else (void)cd::warp_shuffle_idx(1.0, 0); }},
    {"two masks", kMask, [] { if (LANE < 2) (void)cd::warp_shuffle_idx(1, 0, LANE ? 3u : 1u << 5 | 3u); else if (LANE == 5) (void)cd::warp_shuffle_idx(1, 0, 1u << 5 | 3u); }},
    {"a lane that has ended", kNoSource, [] { if (LANE != 5) (void)cd::warp_shuffle_idx(1, 5); }},
    {"a lane at the block barrier", kGone, [] { if (T == 3) __syncthreads(); else (void)cd::warp_match_any(1); __syncthreads(); }},
    {"a match and a shuffle", kOther, [] { if (LANE < 16) (void)cd::warp_match_all(1); else (void)cd::warp_shuffle_idx(1, 0); }},
    {"a ballot of some lanes and a shuffle", "the lanes ", [] { if (LANE < 4) (void)cd::warp_match_any(true, cd::lane_mask(0xFF)); else if (LANE < 8) (void)cd::warp_shuffle_idx(1, 0, 0xFFu); }},
};
static const Stop kMeets[] = {
    {"a width of one does not wait", nullptr, [] { if (LANE == 7) same(cd::warp_shuffle_idx<1>(LANE, 0).data, 7); }},
    {"lanes that have ended, and the rest", nullptr, [] { if (LANE % 2) same(cd::warp_shuffle_up<8>(LANE, 2, 0xAAAAAAAAu).data, LANE % 8 == 1 ? LANE : LANE - 2); }},
    {"a group that a match finds", nullptr, [] {
       const cd::lane_mask m = cd::warp_match_any(LANE % 5);
       same(cd::warp_shuffle_idx(LANE, int(LANE % 5), m.value()).data, LANE % 5), same(cd::warp_match_all(LANE % 5, m), 1);
     }},
    {"bytes and words", nullptr, [] { same(LANE < 16 ? (unsigned char)cd::warp_shuffle_idx((unsigned char)LANE, 17) : u32(cd::warp_shuffle_idx(LANE, 17)), 17); }},
};
#ifdef CUDA_EMU_SHARED_RACES
static const char* const kRace = "a data race in shared memory";
#else
static const char* const kRace = nullptr;
#endif
static const Stop kOrders[] = {
    {"a shuffle between a write and a read", kRace, [] { if (!T) S32[0] = 7; (void)cd::warp_shuffle_idx(1, 0); if (T == 1) sink = S32[0]; }},
    {"a shuffle of some lanes there", kRace, [] { if (!T) S32[0] = 7; if (LANE < 4) (void)cd::warp_shuffle_idx(1, 0, 15u); if (T == 1) sink = S32[0]; }},
    {"a match there", kRace, [] { if (!T) S32[0] = 7; (void)cd::warp_match_any(true, cd::lane_mask()  | cd::lane_mask::all()); if (T == 1) sink = S32[0]; }},
    {"and a __syncwarp behind it", nullptr, [] { if (!T) S32[0] = 7; (void)cd::warp_shuffle_idx(1, 0); __syncwarp(); if (T == 1) sink = S32[0]; }},
};

int main(int argc, char** argv) {
  emu::require_build();
  const std::string mode = argc > 1 ? argv[1] : "";
  emu::shared_region(region, sizeof region);
  if (mode == "values") {
    if (argc > 2) emu::B.rng = strtoull(argv[2], nullptr, 10);
#define RUN(name, ...) run<__VA_ARGS__>(#name);
    CASES(RUN)
    return 0;
  }
  if (mode != "cases") return 2;
  for (const char* order : {"legacy", "ascending", "descending", "interleaved:3"}) {
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    const auto all = [&](const auto& list) {
      for (const Stop& c : list) one(std::string(c.name) + ", " + order, c.error, [&] { emu::run_grid(2, 64, 128, c.kernel); });
    };
    all(kStops), all(kMeets), all(kOrders);
  }
  one("on the host", "a warp instruction outside a running lane", [] { (void)cd::warp_shuffle_idx(1, 0); });
  one("a lane mask on the host", "a warp instruction outside a running lane", [] { (void)cd::lane_mask::this_lane(); });
  return told();
}
