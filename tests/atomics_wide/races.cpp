// SPDX-License-Identifier: Apache-2.0
// The atomics of 16-bit numbers, vectors and 128 bits under the race check, and the loads and stores with a cache hint. Synthetic, on the CPU: no claim about a device's order or time.
#define CUDA_EMU_ATOMICS
#define CUDA_EMU_ENABLE_CACHE_HINTS
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "shared_races.h"
#include <cuda_bf16.h>
#include "calls.h"

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define ME blockIdx.x
alignas(128) Words region[512], g[64];
volatile uint32_t sink;
const char kRace[] = "a data race in global memory", kShared[] = "a data race in shared memory";
const char* const kNames[] = {NAMES};
#undef CALL
constexpr int kFunctions = sizeof kNames / sizeof *kNames;
int f;
Input kIn;  // what a compare-and-swap finds is what it wants
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  emu::register_global_memory(g, sizeof g);
  setenv("CUDA_EMU_WARP_ORDER", "ascending", 1);
  for (f = 0; f < kFunctions; f++) {
    const std::string name = kNames[f];
    const bool block = name.find("_block ") != std::string::npos;
    one(name + " in a block", nullptr, [] { emu::run_grid(1, 64, 512, [] { called(f, g, kIn); if (in_shared(f)) called(f, region, kIn); }); });
    one(name + " in two blocks", block ? kRace : nullptr, [] { emu::run_grid(2, 32, 512, [] { called(f, g, kIn); }); });
    one(name + " and a plain read", kRace, [] { emu::run_grid(1, 64, 512, [] { if (!T) called(f, g, kIn); if (T == 40) sink = *(uint8_t*)g; }); });
    one(name + " and a plain write", kRace, [] { emu::run_grid(1, 64, 512, [] { if (!T) *(uint8_t*)g = 0; if (T == 40) called(f, g, kIn); }); });
    if (in_shared(f)) one(name + " and a plain write in shared memory", kShared, [] { emu::run_grid(1, 64, 512, [] { if (!T) *(uint8_t*)region = 0; if (T == 40) called(f, region, kIn); }); });
    one(name + " behind a barrier", nullptr, [] { emu::run_grid(1, 64, 512, [] { if (!T) g[0].at[0] = 0; __syncthreads(); called(f, g, kIn); __syncthreads(); if (T == 1) g[0].at[0] = 1; }); });
  }
  const auto two = [](void (*kernel)()) { emu::run_grid(2, 64, 512, kernel); };
  // A vector is not one access. Each element is, so it goes with the atomics on that element.
  one("float4, and float on its last element", nullptr, [&] { two([] { if (T == 40 * ME) { if (ME) atomicAdd((float*)g + 3, 1.0f); else atomicAdd((float4*)g, float4{1, 1, 1, 1}); } }); });
  one("float4, and a plain read of its last element", kRace, [&] { two([] { if (T == 40 * ME) { if (ME) sink = ((uint32_t*)g)[3]; else atomicAdd((float4*)g, float4{1, 1, 1, 1}); } }); });
  one("float4 of a block, and float on its last element in another block", kRace, [&] { two([] { if (T == 40 * ME) { if (ME) atomicAdd((float*)g + 3, 1.0f); else atomicAdd_block((float4*)g, float4{1, 1, 1, 1}); } }); });
  one("a pair of FP16, and one on its high half", nullptr, [&] { two([] { if (T == 40 * ME) { if (ME) atomicAdd((half*)g + 1, half{0x3C00}); else atomicAdd((half2*)g, half2{}); } }); });
  one("a pair of BF16, and a word of 32 bits", kRace, [&] { two([] { if (T == 40 * ME) { if (ME) atomicAdd((unsigned*)g, 1u); else atomicAdd((__nv_bfloat162*)g, __nv_bfloat162{}); } }); });
  one("float2, and an atomic behind it", nullptr, [&] { two([] { if (T == 40 * ME) { if (ME) atomicAdd((float*)g + 2, 1.0f); else atomicAdd((float2*)g, float2{1, 1}); } }); });
  one("128 bits, and a word of 64 bits in it", kRace, [&] { two([] { if (T == 40 * ME) { if (ME) atomicAdd((unsigned long long*)g + 1, 1ull); else atomicExch((Pointer*)g, Pointer{1, 2}); } }); });
  // One that finds another value writes nothing.
  one("a plain read, and an atomicCAS of 128 bits that finds another value", nullptr, [&] { two([] { if (!ME && !T) sink = *(uint8_t*)g; if (ME && !T) atomicCAS((Pointer*)g, Pointer{1, 2}, Pointer{3, 4}); }); });
  one("a plain read, and an atomicCAS of 128 bits that writes", kRace, [&] { two([] { if (!ME && !T) sink = *(uint8_t*)g; if (ME && !T) atomicCAS((Pointer*)g, Pointer{0, 0}, Pointer{3, 4}); }); });
  one("the scope of all elements ends with the vector", nullptr, [&] { two([] { if (T == 3) atomicAdd_block((float4*)g + 1 + ME, float4{}), atomicAdd((float4*)g, float4{}); }); });
  one("published by atomicExch of 128 bits, read by atomicCAS", nullptr, [&] {
    two([] {
      if (!ME && !T) g[8].at[0] = 7, __threadfence(), atomicExch((Pointer*)g, Pointer{1, 2});
      if (ME && !T) { if (atomicCAS((Pointer*)g, Pointer{9, 9}, Pointer{}).tag != 1) emu::stop("the flag is not up"); __threadfence(); sink = uint32_t(g[8].at[0]); }
    });
  });
  // A cache hint orders nothing.
  one("a store and a load with a hint", kRace, [&] { two([] { if (!ME && !T) __stcg((float4*)g, float4{}); if (ME && !T) sink = uint32_t(__ldcv((const int*)g + 3)); }); });
  one("a store and a load with a hint, and a barrier", nullptr, [&] { two([] { if (!T) __stwt((float4*)g + ME, float4{}); __syncthreads(); if (T == 40) sink = uint32_t(__ldlu((const int*)g + 4 * ME)); }); });
  one("two loads with a hint", nullptr, [&] { two([] { sink = uint32_t(__ldca((const int*)g) + __ldcs((const int*)g) + __ldcg((const int*)g)); }); });
  return told();
}
