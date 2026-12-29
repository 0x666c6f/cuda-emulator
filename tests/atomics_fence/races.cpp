// SPDX-License-Identifier: Apache-2.0
// The same functions under the race check. Synthetic, on the CPU.
#define CUDA_EMU_ATOMIC_XOR_U32
#define CUDA_EMU_ATOMIC_XOR_U64
#define CUDA_EMU_ATOMIC_ADD_U64
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "shared_races.h"

#include "cases.h"

namespace {
using u64 = unsigned long long;
alignas(128) uint8_t region[8192];
alignas(128) u64 g[16];
volatile u64 sink;
#define T threadIdx.x
#define S32 ((uint32_t*)region)
#define S64 ((u64*)region)
#define G32 ((uint32_t*)g)
const char kGlobal[] = "a data race in global memory", kShared[] = "a data race in shared memory";

struct Case {
  const char* name;
  const char* error;
  uint32_t blocks;
  void (*kernel)();
};
const Case kCases[] = {
    {"XOR of 32 bits by all lanes", nullptr, 2, [] { atomicXor(G32, T); atomicXor(S32, T); }},
    {"XOR of 64 bits by all lanes", nullptr, 2, [] { atomicXor(g, u64(T)); atomicXor(S64, u64(T)); }},
    {"add of 64 bits by all lanes", nullptr, 2, [] { atomicAdd(g, u64(T)); atomicAdd(S64, u64(T)); }},
    {"XOR and add on one word of 64 bits", nullptr, 2, [] { if (T & 1u) atomicAdd(g, 1ull); else atomicXor(g, 1ull); }},
    {"both halves of a word by 32 bits", nullptr, 1, [] { atomicXor(G32 + (T & 1u), 1u); }},
    {"the lower half of a word of 64 bits", kGlobal, 1, [] { if (!T) atomicAdd(g, 1ull); if (T == 1) atomicXor(G32, 1u); }},
    {"the upper half of a word of 64 bits", kShared, 1, [] { if (!T) atomicXor(S64, 1ull); if (T == 1) atomicXor(S32 + 1, 1u); }},
    {"a load and an XOR of 32 bits", kGlobal, 1, [] { if (!T) sink = G32[0]; if (T == 1) atomicXor(G32, 1u); }},
    {"a load and an XOR of 64 bits", kShared, 1, [] { if (!T) sink = S64[0]; if (T == 1) atomicXor(S64, 1ull); }},
    {"a load and an add of 64 bits", kGlobal, 1, [] { if (!T) sink = g[0]; if (T == 1) atomicAdd(g, 1ull); }},
    {"a load of the last byte and an add of 64 bits", kGlobal, 1, [] { if (!T) sink = ((uint8_t*)g)[7]; if (T == 1) atomicAdd(g, 1ull); }},
    {"a load behind the word", nullptr, 1, [] { if (!T) sink = ((uint8_t*)g)[8]; if (T == 1) atomicAdd(g, 1ull); }},
    {"a store and an XOR of 64 bits", kGlobal, 1, [] { if (!T) g[0] = 1; if (T == 1) atomicXor(g, 1ull); }},
    {"a block barrier between an add and a load", nullptr, 1, [] { atomicAdd(S64, 1ull); __syncthreads(); sink = S64[0]; }},
    {"a warp barrier between an XOR and a load", nullptr, 1, [] { if (T < 32) { atomicXor(S32, 1u); __syncwarp(); sink = S32[0]; } }},
    {"a warp barrier does not order another warp", kShared, 1, [] { atomicXor(S32, 1u); __syncwarp(); if (T == 40) sink = S32[0]; }},
    {"an atomic does not order other words", kGlobal, 1, [] { if (!T) g[1] = 1; atomicXor(g, 1ull); if (T == 1) sink = g[1]; }},
    {"another block's load", kGlobal, 2, [] { if (!T && !blockIdx.x) atomicAdd(g, 1ull); if (!T && blockIdx.x) sink = g[0]; }},
    {"a fence alone orders nothing", kGlobal, 1, [] { if (!T) { g[1] = 1; __threadfence(); } if (T == 1) { __threadfence(); sink = g[1]; } }},
    {"__threadfence_block by one lane", nullptr, 1, [] { if (T == 3) __threadfence_block(); }},
    {"__threadfence_system by all lanes", nullptr, 1, [] { __threadfence_system(); }},
    {"a race before a fence is told first", kGlobal, 1, [] { g[0] = T; __syncthreads(); __threadfence(); }},
    {"a fence that no lane reaches", nullptr, 1, [] { if (T == 64) __threadfence(); }},
};
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  emu::register_global_memory(g, sizeof g);
  for (uint64_t seed : {1ull, 2ull, 3ull})
    for (const Case& c : kCases)
      one(std::string(c.name) + ", seed " + std::to_string(seed), c.error, [&] {
        emu::B.rng = seed;
        emu::run_grid(c.blocks, 64, 256, c.kernel);
      });
  return told();
}
