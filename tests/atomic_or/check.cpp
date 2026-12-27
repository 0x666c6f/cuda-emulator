#include <cstdio>
#include <cstring>

#define SPARKPLUG_EMU_ATOMIC_OR_U32
#include "cuda_builtins.h"

namespace {
alignas(128) thread_local uint32_t words[2048];

bool scalar() {
  // Literal words keep this independent of both the implementation and the lane replay.
  constexpr uint32_t masks[] = {0x80000005u, 0x80000005u, 0u, 0xffffffffu};
  constexpr uint32_t states[] = {0x40000002u, 0xc0000007u, 0xc0000007u, 0xc0000007u, 0xffffffffu};
  uint32_t value = states[0];
  uint32_t old[4] = {}, stored[4] = {};
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 7) return;
    for (unsigned i = 0; i < 4; ++i) {
      old[i] = atomicOr(&value, masks[i]);
      stored[i] = value;
    }
  });
  for (unsigned i = 0; i < 4; ++i) {
    if (old[i] != states[i] || stored[i] != states[i + 1]) {
      std::fprintf(stderr, "step %u: old %08x stored %08x\n", i, old[i], stored[i]);
      return false;
    }
  }
  return true;
}

bool flags(uint64_t seed) {
  emu::B.rng = seed;
  uint32_t control[] = {17, 0x40000000u, 23};
  // Record the scheduler's order without using either atomic as an oracle.
  struct Event {
    uint32_t block, lane, global_old, shared_old;
  };
  Event events[128] = {};
  unsigned count = 0;
  emu::run_grid(2, 64, 4, [&] {
    const auto t = threadIdx.x, b = blockIdx.x;
    if (!t) words[0] = 0x20000000u;
    __syncthreads();
    auto& e = events[count++];
    e.block = b;
    e.lane = t;
    e.global_old = atomicOr(control + 1, 0x80000000u | (1u << (8 * b + t % 8)));
    e.shared_old = atomicOr(words, 1u << (t % 16));
    __syncthreads();
    if (atomicOr(words, 0u) != 0x2000ffffu) emu::stop("wrong shared flags");
  });
  if (count != 128) return false;
  uint32_t global = 0x40000000u, local[] = {0x20000000u, 0x20000000u};
  for (const auto& e : events) {
    if (e.global_old != global || e.shared_old != local[e.block]) return false;
    global |= 0x80000000u | (1u << (8 * e.block + e.lane % 8));
    local[e.block] |= 1u << (e.lane % 16);
  }
  return control[0] == 17 && control[1] == 0xc000ffffu && control[2] == 23;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  emu::shared_region(words, sizeof words);
  if (!strcmp(mode, "scalar")) return scalar() ? 0 : 1;
  if (!strcmp(mode, "values")) {
    for (uint64_t seed : {1ull, 2ull, 3ull})
      if (!flags(seed)) return 1;
    return 0;
  }
  uint32_t weight = 7;
  emu::weights(&weight, sizeof weight);
  if (!strcmp(mode, "atomic_or_host")) atomicOr(words, 1u);
  emu::run_grid(1, 32, 4, [&] {
    if (threadIdx.x != 7) return;
    if (!strcmp(mode, "atomic_or_null")) atomicOr(nullptr, 1u);
    if (!strcmp(mode, "atomic_or_unaligned")) atomicOr((uint32_t*)((char*)words + 1), 1u);
    if (!strcmp(mode, "atomic_or_guard")) atomicOr(words + 1, 0u);
    if (!strcmp(mode, "atomic_or_weights")) atomicOr(&weight, 1u);
  });
  return 2;
}
