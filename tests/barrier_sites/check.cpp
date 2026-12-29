// SPDX-License-Identifier: Apache-2.0
// emu::one_block_barrier: the warps of a block meet at different __syncthreads() of the source. Built with and without the race check.
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#define CUDA_EMU_ENABLE_SYNCTHREADS_COUNT
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

#include "../atomics_fence/cases.h"

#include <thread>

namespace {
#define T threadIdx.x
#define WARP (T / 32)
constexpr uint32_t kRounds = 5;
const char kSites[] = "threads of a block are at different barriers (", kWarp[] = "lanes of a warp are at different barriers (";
const char kVote[] = "threads of a block are at different barriers, and not all of them at a __syncthreads() (";
const char kLeft[] = "some threads left the kernel, others wait at a barrier (";
alignas(128) thread_local uint8_t region[8192];
#define S32 ((uint32_t*)region)
uint32_t g[64];
volatile uint32_t sink;

void same(uint32_t got, uint32_t want) {
  if (got != want) emu::stop("another value");
}
// Warps 2 and 3 write a buffer and warps 0 and 1 read it, round by round, each half with barriers of its own.
void halves() {
  if (WARP >= 2) {
    for (uint32_t r = 0; r < kRounds; r++) {
      S32[T] = 1000 * r + T;
      __syncthreads();
      __syncthreads();
    }
  } else {
    for (uint32_t r = 0; r < kRounds; r++) {
      __syncthreads();
      same(S32[T + 64], 1000 * r + T + 64);
      __syncthreads();
    }
  }
  __syncthreads();
}
// Each warp has a barrier of its own, one of them in a function and one behind a __syncwarp().
void at_the_end() { __syncthreads(); }
void four() {
  S32[T] = T + 1;
  if (WARP == 0) __syncthreads();
  if (WARP == 1) at_the_end();
  if (WARP == 2) __syncwarp(), __syncthreads();
  if (WARP == 3) { __syncthreads(); }
  same(S32[(T + 32) % 128], (T + 32) % 128 + 1);
}
void in_a_warp() { if (T == 70) __syncthreads(); else __syncthreads(); }
void odd_lanes() { if (T % 2) __syncthreads(); else __syncthreads(); }
void missing_warp() { if (WARP == 1) return; if (WARP) __syncthreads(); else __syncthreads(); }
void missing_lane() { if (T == 127) return; if (WARP) __syncthreads(); else __syncthreads(); }
void one_fewer() { if (WARP) { __syncthreads(); __syncthreads(); } else __syncthreads(); }
void with_or() { if (WARP) __syncthreads(); else sink = __syncthreads_or(1); }
void or_behind() { if (WARP == 3) sink = __syncthreads_or(1); else __syncthreads(); }
void two_votes() { if (WARP) sink = __syncthreads_count(1); else sink = __syncthreads_or(1); }
void votes() { same(__syncthreads_or(T == 5), 1); same(__syncthreads_count(T < 7), 7); halves(); }
void with_syncwarp() { if (WARP) __syncthreads(); else for (;;) { if (T == 3) __syncthreads(); else __syncwarp(); } }
[[maybe_unused]] void no_barrier() { if (WARP >= 2) S32[T] = 1; else sink = S32[T + 64]; }
[[maybe_unused]] void behind_another() { if (WARP >= 2) { __syncthreads(); S32[T] = 1; } else { __syncthreads(); sink = S32[T + 64]; } }
// The second block raises what the first one waits for.
void two_blocks() {
  halves();
  if (blockIdx.x) { if (!T) ((volatile uint32_t*)g)[0] = 1; }
  else for (uint32_t there = 0; !there;) {
    if (!T) S32[200] = ((volatile uint32_t*)g)[0];
    if (WARP) __syncthreads(); else __syncthreads();
    there = S32[200];
    __syncthreads();
  }
}

struct Case {
  const char* name;
  const char* strict;  // the end by default
  const char* met;     // the end with one_block_barrier
  void (*kernel)();
} const kCases[] = {
    {"two halves", kSites, nullptr, halves},
    {"four warps", kSites, nullptr, four},
    {"votes, and then two halves", kSites, nullptr, votes},
    {"one lane of a warp elsewhere", kSites, kWarp, in_a_warp},
    {"odd lanes elsewhere", kSites, kWarp, odd_lanes},
    {"a warp that has left", kLeft, kLeft, missing_warp},
    {"a lane that has left", kLeft, kLeft, missing_lane},
    {"one barrier fewer", kSites, kLeft, one_fewer},
    {"a vote and a barrier", kSites, kVote, with_or},
    {"a barrier and a vote", kSites, kVote, or_behind},
    {"two votes", kSites, kVote, two_votes},
    {"a lane at the barrier and the others at __syncwarp", "__syncwarp named lane did not reach the barrier", "__syncwarp named lane did not reach the barrier", with_syncwarp},
#ifdef CUDA_EMU_SHARED_RACES
    {"no barrier", "a data race in shared memory", "a data race in shared memory", no_barrier},
    {"both behind the barrier", kSites, "a data race in shared memory", behind_another},
#endif
};
}  // namespace

int main() {
  const auto own = [] { emu::shared_region(region, sizeof region); };
  own();
  for (const char* order : {"legacy", "ascending", "descending", "interleaved:3"})
    for (const bool on : {false, true})
      for (const Case& c : kCases)
        one(std::string(c.name) + (on ? ", one barrier, " : ", strict, ") + order, on ? c.met : c.strict, [&] {
          setenv("CUDA_EMU_WARP_ORDER", order, 1);
          if (on) emu::one_block_barrier(true);
          emu::run_grid(2, 128, 1024, c.kernel);
        });
  one("taken back", kSites, [] { emu::one_block_barrier(true); emu::run_grid(1, 128, 1024, halves); emu::one_block_barrier(false); emu::run_grid(1, 128, 1024, halves); });
  one("of one host thread alone", kSites, [&] { emu::one_block_barrier(true); std::thread([&] { own(); emu::run_grid(1, 128, 1024, halves); }).join(); });
  one("inside a kernel", "emu::one_block_barrier inside a kernel", [] { emu::run_grid(1, 128, 1024, [] { emu::one_block_barrier(true); }); });
  one("blocks side by side, strict", kSites, [&] { emu::blocks_together(2, own); emu::run_grid(2, 128, 1024, two_blocks); });
  one("blocks side by side, one barrier", nullptr, [&] { emu::one_block_barrier(true); emu::blocks_together(2, own); emu::run_grid(2, 128, 1024, two_blocks); });
  return told();
}
