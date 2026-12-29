// SPDX-License-Identifier: Apache-2.0
// Every function of emu/atomics.h under the race check. Synthetic, on the CPU: no claim about a device's order or time.
#define CUDA_EMU_ATOMICS
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "shared_races.h"
#include "calls.h"

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define ME blockIdx.x
alignas(128) uint8_t region[8192];
alignas(128) uint64_t g[64];
volatile uint32_t sink;
const char kRace[] = "a data race in global memory", kShared[] = "a data race in shared memory";
const char* const kNames[] = {NAMES};
#undef CALL
constexpr int kFunctions = sizeof kNames / sizeof *kNames;
int f;
const Input kIn = {0, 1, 0};
#define S64 ((uint64_t*)region)
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  emu::register_global_memory(g, sizeof g);
  setenv("CUDA_EMU_WARP_ORDER", "ascending", 1);
  for (f = 0; f < kFunctions; f++) {
    const std::string name = kNames[f];
    const bool block = name.find("_block ") != std::string::npos;
    // All lanes of two warps, without a barrier.
    one(name + " in a block", nullptr, [] { emu::run_grid(1, 64, 128, [] { called(f, g, kIn); called(f, S64, kIn); }); });
    one(name + " in two blocks", block ? kRace : nullptr, [] { emu::run_grid(2, 32, 128, [] { called(f, g, kIn); }); });
    one(name + " and a plain read", kRace, [] { emu::run_grid(1, 64, 128, [] { if (!T) called(f, g, kIn); if (T == 40) sink = uint32_t(*(uint8_t*)g); }); });
    one(name + " and a plain write", kShared, [] { emu::run_grid(1, 64, 128, [] { if (!T) S64[0] = 0; if (T == 40) called(f, S64, kIn); }); });
    one(name + " behind a barrier", nullptr, [] { emu::run_grid(1, 64, 128, [] { if (!T) S64[0] = 0; __syncthreads(); called(f, S64, kIn); __syncthreads(); if (T == 1) S64[0] = 1; }); });
  }
  // What is before a compare-and-swap that finds another value, and writes nothing.
  const auto two = [](void (*kernel)()) { emu::run_grid(2, 64, 128, kernel); };
  one("two reads by atomicCAS", nullptr, [&] { two([] { if (T == ME) atomicCAS((unsigned*)g, 5u, 6u); if (T == 40) sink = *(volatile unsigned*)g; }); });
  one("a plain read, and an atomicCAS that finds another value", nullptr, [&] { two([] { if (!ME && !T) sink = *(unsigned*)g; if (ME && !T) atomicCAS((unsigned*)g, 5u, 6u); }); });
  one("a plain read, and an atomicCAS that writes", kRace, [&] { two([] { if (!ME && !T) sink = *(unsigned*)g; if (ME && !T) atomicCAS((unsigned*)g, 0u, 6u); }); });
  one("an atomic of a block, and one of the device in another block", kRace, [&] { two([] { if (!ME && !T) atomicAdd_block((int*)g, 1); if (ME && !T) atomicAdd((int*)g, 1); }); });
  one("an atomic of the device, and one of a block in another block", kRace, [&] { two([] { if (!ME && !T) atomicOr((int*)g, 1); if (ME && !T) atomicOr_block((int*)g, 1); }); });
  one("an atomic of the device, and atomicCAS_block in another block", kRace, [&] { two([] { if (!ME && !T) atomicOr((int*)g, 1); if (ME && !T) atomicCAS_block((int*)g, 1, 1); }); });
  one("an atomic of a block, and a volatile read in another block", kRace, [&] { two([] { if (!ME && !T) atomicAdd_block((int*)g, 1); if (ME && !T) sink = *(volatile int*)g; }); });
  one("an atomic of a block, a fence, one of the device and a fence", nullptr, [&] {
    two([] {
      if (!ME && !T) atomicAdd_block((int*)g, 1), __threadfence(), atomicExch((int*)g + 8, 1);
      if (ME && !T) { sink = *(volatile int*)(g + 4); __threadfence(); atomicAdd((int*)g, 1); }
    });
  });
  one("the scope of an atomic is not that of the next", nullptr, [&] { two([] { if (T == 3) atomicAdd_block((int*)g + 8 + ME, 1), atomicAdd((int*)g, 1); }); });
  one("words of two sizes", kRace, [&] { two([] { if (!ME && !T) atomicAdd((int*)g, 1); if (ME && !T) atomicAdd((unsigned long long*)g, 1ull); }); });
  one("published by atomicExch, read by atomicCAS", nullptr, [&] {
    two([] {
      if (!ME && !T) g[8] = 7, __threadfence(), atomicExch((unsigned*)g, 1u);
      if (ME && !T) { if (atomicCAS((unsigned*)g, 1u, 2u) != 1u) emu::stop("the flag is not up"); __threadfence(); sink = uint32_t(g[8]); }
    });
  });
  one("the same without the second fence", kRace, [&] {
    two([] {
      if (!ME && !T) g[8] = 7, __threadfence(), atomicExch((unsigned*)g, 1u);
      if (ME && !T) { atomicCAS((unsigned*)g, 1u, 2u); sink = uint32_t(g[8]); }
    });
  });
  return told();
}
