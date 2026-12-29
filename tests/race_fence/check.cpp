// SPDX-License-Identifier: Apache-2.0
// What a fence orders, under the race check. Synthetic, on the CPU: no claim about a device's order or time.
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_ATOMIC_ADD_U64
#define CUDA_EMU_ATOMIC_MAX_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "shared_races.h"

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define B0 (blockIdx.x == 0)
#define B1 (blockIdx.x == 1)
#define B2 (blockIdx.x == 2)
alignas(128) uint8_t region[8192];
#define S32 ((uint32_t*)region)
alignas(128) uint32_t g[256];  // g[0], g[1], g[2]: flags. Data from g[8] on
volatile uint32_t sink;
const char kRace[] = "a data race in global memory", kShared[] = "a data race in shared memory";

uint32_t look(const uint32_t* p) { return *(const volatile uint32_t*)p; }
void none() {}
void next() { __shfl_xor_sync(~0u, T, 1); }  // lets the other lanes go first, and orders no memory
typedef void (*Fence)();

// Lane 0 of block 0 writes and raises a flag, and lane 3 of block 1 looks at the flag and reads.
template <Fence Before, Fence Behind>
void publish() {
  if (B0 && T == 0) {
    g[8] = 7;
    Before();
    atomicAdd(g, 1u);
  }
  if (B1 && T == 3) {
    if (look(g) != 1) emu::stop("the flag is not up");
    Behind();
    sink = g[8];
  }
}
// The same between two warps of one block. The first warp runs first.
template <Fence Before, Fence Behind>
void in_block() {
  if (T == 0) {
    g[8] = 7, S32[8] = 7;
    Before();
    atomicAdd(S32, 1u);
  }
  if (T == 40) {
    if (look(S32) != 0xCDCDCDCDu + 1u) emu::stop("the flag is not up");
    Behind();
    sink = g[8] + S32[8];
  }
}
// As a kernel does it: all lanes write, a fence, a barrier, one lane counts. One lane looks, a barrier, a fence, all lanes read.
template <Fence Before, Fence Late, Fence Behind>
void all_lanes() {
  if (B0) {
    g[64 + T] = T;
    Before();
    __syncthreads();
    if (T == 0) Late(), atomicAdd(g, 1u);
  } else {
    if (T == 0) S32[1] = look(g);
    __syncthreads();
    if (S32[1] != 1) emu::stop("the flag is not up");
    Behind();
    sink = g[64 + (T + 40) % 64];
  }
}
void first_lane() { if (T == 0) __threadfence(); }

struct Case {
  const char* name;
  const char* error;
  uint32_t blocks;
  void (*kernel)();
};
const Case kCases[] = {
    // two blocks
    {"published", nullptr, 2, publish<__threadfence, __threadfence>},
    {"published by system fences", nullptr, 2, publish<__threadfence_system, __threadfence_system>},
    {"published by one of each", nullptr, 2, publish<__threadfence, __threadfence_system>},
    {"no fence of the writer", kRace, 2, publish<none, __threadfence>},
    {"no fence of the reader", kRace, 2, publish<__threadfence, none>},
    {"no fence", kRace, 2, publish<none, none>},
    {"a block fence of the writer", kRace, 2, publish<__threadfence_block, __threadfence>},
    {"a block fence of the reader", kRace, 2, publish<__threadfence, __threadfence_block>},
    {"block fences", kRace, 2, publish<__threadfence_block, __threadfence_block>},
    {"a store behind the flag, by a published reader", nullptr, 2, [] {
      if (B0 && !T) { sink = g[8]; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); g[8] = 1; } }},
    {"the flag read by an atomic", nullptr, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = atomicAdd(g, 1u); __threadfence(); sink = g[8]; } }},
    {"the flag read by an atomic that changes nothing", nullptr, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicMax(g, 5u); }
      if (B1 && !T) { sink = atomicMax(g, 1u); __threadfence(); sink = g[8]; } }},
    {"a flag of 64 bits", nullptr, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd((unsigned long long*)g, 1ull); }
      if (B1 && !T) { sink = *(const volatile unsigned long long*)g; __threadfence(); sink = g[8]; } }},
    {"half of a flag of 64 bits", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd((unsigned long long*)g, 1ull); }
      if (B1 && !T) { sink = look(g); __threadfence(); sink = g[8]; } }},
    {"fences and nothing read between", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); __threadfence(); }
      if (B1 && !T) { __threadfence(); sink = g[8]; } }},
    {"another flag read", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g + 1); __threadfence(); sink = g[8]; } }},
    {"the writer's fence behind the flag", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; atomicAdd(g, 1u); __threadfence(); }
      if (B1 && !T) { sink = look(g); __threadfence(); sink = g[8]; } }},
    {"the data behind the writer's fence", kRace, 2, [] {
      if (B0 && !T) { __threadfence(); g[8] = 7; atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); sink = g[8]; } }},
    {"the reader's fence before the flag", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { __threadfence(); sink = look(g); sink = g[8]; } }},
    {"the data read before the reader's fence", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); sink = g[8]; __threadfence(); } }},
    {"another lane reads", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && T == 1) { sink = look(g); __threadfence(); }
      if (B1 && T == 2) sink = g[8]; }},
    {"another lane writes", kRace, 2, [] {
      if (B0 && T == 1) g[8] = 7;
      if (B0 && T == 2) { __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); sink = g[8]; } }},
    {"a block fence, and then one for all", nullptr, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence_block(); __threadfence(); sink = g[8]; } }},
    {"two flags, one fence", nullptr, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); g[9] = 8; __threadfence(); atomicAdd(g + 1, 1u); }
      if (B1 && !T) { sink = look(g + 1); __threadfence(); sink = g[8] + g[9]; } }},
    {"only the first of two flags read", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); g[9] = 8; __threadfence(); atomicAdd(g + 1, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); sink = g[8] + g[9]; } }},
    // three blocks
    {"a chain of atomics on the flag", nullptr, 3, [] {
      if ((B0 || B1) && !T) { g[8 + blockIdx.x] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B2 && !T) { sink = look(g); __threadfence(); sink = g[8] + g[9]; } }},
    {"a chain with an atomic of a lane without a fence", nullptr, 3, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) atomicAdd(g, 1u);
      if (B2 && !T) { sink = look(g); __threadfence(); sink = g[8]; } }},
    {"the data of the lane without a fence", kRace, 3, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { g[9] = 7; atomicAdd(g, 1u); }
      if (B2 && !T) { sink = look(g); __threadfence(); sink = g[8] + g[9]; } }},
    {"passed on by a second flag", nullptr, 3, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); atomicAdd(g + 1, 1u); }
      if (B2 && !T) { sink = look(g + 1); __threadfence(); sink = g[8]; } }},
    {"passed on without a fence between", kRace, 3, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { __threadfence(); sink = look(g); atomicAdd(g + 1, 1u); }
      if (B2 && !T) { sink = look(g + 1); __threadfence(); sink = g[8]; } }},
    {"passed on in the block by a barrier", nullptr, 3, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1) { if (T == 5) { sink = look(g); __threadfence(); } __syncthreads(); if (T == 50) { sink = g[8]; __threadfence(); atomicAdd(g + 1, 1u); } }
      if (B2 && !T) { sink = look(g + 1); __threadfence(); sink = g[8]; } }},
    {"a store behind two reads, one of them not published", kRace, 3, [] {
      if (B0 && !T) { sink = g[8]; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) sink = g[8];
      if (B2 && !T) { sink = look(g); __threadfence(); g[8] = 1; } }},
    {"a store behind two published reads", nullptr, 3, [] {
      if ((B0 || B1) && !T) { sink = g[8]; __threadfence(); atomicAdd(g, 1u); }
      if (B2 && !T) { sink = look(g); __threadfence(); g[8] = 1; } }},
    // all lanes, as in a kernel
    {"all lanes: fence, barrier, count", nullptr, 2, all_lanes<__threadfence, none, __threadfence>},
    {"all lanes: the one that counts has the fence, behind the barrier", nullptr, 2, all_lanes<none, __threadfence, __threadfence>},
    {"all lanes: the one that counts has the fence, before the barrier", kRace, 2, all_lanes<first_lane, none, __threadfence>},
    {"all lanes: no fence of the writers", kRace, 2, all_lanes<none, none, __threadfence>},
    {"all lanes: no fence of the readers", kRace, 2, all_lanes<__threadfence, none, none>},
    {"all lanes: a fence of one reader", kRace, 2, all_lanes<__threadfence, none, first_lane>},
    {"all lanes: block fences of the writers", kRace, 2, all_lanes<__threadfence_block, none, __threadfence>},
    {"all lanes: block fences of the readers", kRace, 2, all_lanes<__threadfence, none, __threadfence_block>},
    {"a warp barrier passes the fence on", nullptr, 2, [] {
      if (B0 && T < 32) { g[64 + T] = T; __threadfence(); __syncwarp(); if (!T) atomicAdd(g, 1u); }
      if (B1 && T < 32) { if (!T) sink = look(g); __syncwarp(); __threadfence(); sink = g[64 + (T + 5) % 32]; } }},
    {"a warp barrier of some lanes", nullptr, 2, [] {
      if (B0 && T < 4) { g[64 + T] = T; __threadfence(); __syncwarp(15u); if (!T) atomicAdd(g, 1u); }
      if (B1 && T < 4) { if (!T) sink = look(g); __syncwarp(15u); __threadfence(); sink = g[64 + (T + 1) % 4]; } }},
    {"a warp barrier without the writer", kRace, 2, [] {
      if (B0 && T < 8) { g[64 + T] = T; __threadfence(); if (T < 4) __syncwarp(15u); if (!T) atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); sink = g[64 + 6]; } }},
    {"a warp barrier does not reach another warp", kRace, 2, [] {
      if (B0) { g[64 + T] = T; __threadfence(); __syncwarp(); if (!T) atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); sink = g[64 + 40]; } }},
    // one block
    {"in a block", nullptr, 1, in_block<__threadfence_block, __threadfence_block>},
    {"in a block, by the other fences", nullptr, 1, in_block<__threadfence, __threadfence_system>},
    {"in a block, by one of each", nullptr, 1, in_block<__threadfence, __threadfence_block>},
    {"in a block, no fence of the writer", kRace, 1, in_block<none, __threadfence_block>},
    {"in a block, no fence of the reader", kRace, 1, in_block<__threadfence_block, none>},
    {"a flag in shared memory is no flag for the next block", kRace, 2, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(S32, 1u); }
      if (B1 && !T) { sink = look(S32); __threadfence(); sink = g[8]; } }},
    {"a published word of shared memory, and one that is not", kShared, 1, [] {
      if (!T) { S32[8] = 7; __threadfence(); atomicAdd(S32, 1u); S32[9] = 7; }
      if (T == 40) { sink = look(S32); __threadfence(); sink = S32[8] + S32[9]; } }},
    // copies
    {"a cp.async of published data", nullptr, 1, [] {
      if (!T) { g[16] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (T == 40) { sink = look(g); __threadfence(); emu::copy_async(S32 + 16, g + 16, 16); emu::copies_commit(); emu::copies_wait<0>(); } }},
    {"a cp.async that began before the fence", kRace, 1, [] {
      if (!T) { g[16] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (T == 40) { emu::copy_async(S32 + 16, g + 16, 16); emu::copies_commit(); sink = look(g); __threadfence(); emu::copies_wait<0>(); } }},
    // the flag itself
    {"a volatile read and an atomic", nullptr, 2, [] { if (T == blockIdx.x) sink = look(g); if (T == 5) atomicAdd(g, 1u); }},
    {"a plain read and an atomic", kRace, 2, [] { if (B0 && !T) atomicAdd(g, 1u); if (B1 && !T) sink = g[0]; }},
    {"a volatile read and a plain store", kRace, 2, [] { if (B0 && !T) g[0] = 1; if (B1 && !T) sink = look(g); }},
    {"a volatile read and a volatile store", kRace, 2, [] { if (B0 && !T) *(volatile uint32_t*)g = 1; if (B1 && !T) sink = look(g); }},
    {"a plain store behind an atomic that was seen", nullptr, 2, [] { if (B0 && !T) atomicAdd(g, 1u); if (B1 && !T) { sink = look(g); g[0] = 0; } }},
    {"the last of all blocks clears the count", nullptr, 3, [] { if (!T && atomicAdd(g, 1u) == 2) g[0] = 0; }},
    {"seen by one lane, cleared by another behind a barrier", nullptr, 2, [] {
      if (B0 && !T) atomicAdd(g, 1u);
      if (B1) { if (!T) sink = look(g); __syncthreads(); if (T == 50) g[0] = 0; } }},
    {"seen by one lane, cleared by another without one", kRace, 2, [] { if (B0 && !T) atomicAdd(g, 1u); if (B1 && !T) sink = look(g); if (B1 && T == 50) g[0] = 0; }},
    {"cleared, and not seen", kRace, 2, [] { if (B0 && !T) atomicAdd(g, 1u); if (B1 && !T) g[0] = 0; }},
    {"cleared, and only the first of two atomics seen", kRace, 3, [] {
      if (B0 && !T) atomicAdd(g, 1u);
      if (B1 && !T) { sink = look(g); __threadfence(); atomicAdd(g + 1, 1u); }
      if (B1 && T == 40) atomicAdd(g, 1u);
      if (B2 && !T) { sink = look(g + 1); __threadfence(); g[0] = 0; } }},
    {"the first of two atomics seen, and passed on by fences", nullptr, 3, [] {
      if (B0 && !T) atomicAdd(g, 1u);
      if (B1 && !T) { sink = look(g); __threadfence(); atomicAdd(g + 1, 1u); }
      if (B2 && !T) { sink = look(g + 1); __threadfence(); g[0] = 0; } }},
    {"an atomic that was seen brings no other word", kRace, 2, [] { if (B0 && !T) { g[8] = 7; atomicAdd(g, 1u); } if (B1 && !T) { sink = look(g); g[8] = 1; } }},
    {"forty atomics seen, then all cleared", nullptr, 2, [] {
      if (T) return;
      for (int i = 0; i < 40; i++) if (B0) atomicAdd(g + 100 + i, 1u); else sink = look(g + 100 + i);
      if (B1) for (int i = 0; i < 40; i++) g[100 + i] = 0; }},
    {"a second atomic seen, by a lane that saw the first", nullptr, 2, [] {
      if (B0 && !T) atomicAdd(g, 1u);
      if (!B1) return;
      if (!T) sink = look(g);
      next();
      if (T == 5) atomicAdd(g, 1u);
      next();
      if (!T) {
        if (look(g) != 2) emu::stop("the second atomic does not come");
        g[0] = 0;
      } }},
    // what the check need not look at
    {"twenty reads, and a store that is behind all but the last", kRace, 1, [] {
      for (uint32_t i = 0; i < 20; i++) { if (T == i) sink = g[8]; next(); }
      if (T < 32) __syncwarp(T == 19 ? 1u << 19 : ~(1u << 19));
      if (T == 31) g[8] = 1; }},
    {"twenty reads, and a store behind them all", nullptr, 1, [] {
      for (uint32_t i = 0; i < 20; i++) { if (T == i) sink = g[8]; next(); }
      __syncwarp();
      if (T == 31) g[8] = 1; }},
    {"a volatile read, a plain read and an atomic", kRace, 1, [] {
      if (T == 0) sink = look(g);
      next();
      if (T == 1) sink = g[0];
      next();
      if (T == 2) atomicAdd(g, 1u); }},
    {"two volatile reads, an atomic and a plain read", kRace, 1, [] {
      if (T < 2) sink = look(g);
      next();
      if (T == 2) atomicAdd(g, 1u);
      next();
      if (T == 3) sink = g[0]; }},
    {"a read and a store in shared memory, behind a barrier", kShared, 1, [] {
      __syncthreads();
      if (T == 0) sink = S32[8];
      next();
      if (T == 1) S32[8] = 1; }},
    {"a read, a barrier and a store in shared memory", nullptr, 1, [] {
      if (T == 0) sink = S32[8];
      __syncthreads();
      if (T == 1) S32[8] = 1; }},
    {"a flag taken back by a plain store", kRace, 3, [] {
      if (B0 && !T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); }
      if (B1 && !T) { sink = look(g); __threadfence(); g[0] = 0; __threadfence(); atomicAdd(g + 1, 1u); }
      if (B2 && !T) { sink = look(g); } }},
};
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  emu::register_global_memory(g, sizeof g);
  setenv("CUDA_EMU_WARP_ORDER", "ascending", 1);
  for (uint64_t seed : {1ull, 2ull, 3ull})
    for (const Case& c : kCases)
      one(std::string(c.name) + ", seed " + std::to_string(seed), c.error, [&] {
        emu::B.rng = seed;
        emu::run_grid(c.blocks, 64, 256, c.kernel);
      });
  // What a launch before has published is no part of the next one, and its accesses are no races.
  one("two launches", nullptr, [] {
    for (int i = 0; i < 2; i++) emu::run_grid(1, 64, 256, [] { if (!T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); } });
    emu::run_grid(2, 64, 256, [] { if (B1 && !T) sink = g[8]; });
  });
  one("a race behind a launch with fences", kRace, [] {
    emu::run_grid(1, 64, 256, [] { if (!T) { g[8] = 7; __threadfence(); atomicAdd(g, 1u); } });
    emu::run_grid(2, 64, 256, [] {
      if (B0 && !T) g[8] = 1;
      if (B1 && !T) { __threadfence(); sink = look(g); __threadfence(); sink = g[8]; }
    });
  });
  return told();
}
