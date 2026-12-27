#include <cstdio>
#include <cstring>

#define SPARKPLUG_EMU_ATOMIC_AND_U32
#include "cuda_builtins.h"

namespace {
alignas(128) thread_local uint32_t words[2048];

bool scalar() {
  // Clear the screen overflow bit twice. Preserve the stop, numeric fault and high bits.
  constexpr uint32_t masks[] = {~1u, ~1u, ~0u, 0x7fffffffu, 0u, ~0u};
  constexpr uint32_t states[] = {0x80000007u, 0x80000006u, 0x80000006u, 0x80000006u, 6u, 0u, 0u};
  uint32_t value = states[0];
  uint32_t old[6] = {}, stored[6] = {};
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 7) return;
    for (unsigned i = 0; i < 6; ++i) {
      old[i] = atomicAnd(&value, masks[i]);
      stored[i] = value;
    }
  });
  for (unsigned i = 0; i < 6; ++i) {
    if (old[i] != states[i] || stored[i] != states[i + 1]) {
      std::fprintf(stderr, "step %u: old %08x stored %08x\n", i, old[i], stored[i]);
      return false;
    }
  }
  return true;
}

bool grid(uint64_t seed) {
  emu::B.rng = seed;
  uint32_t control[] = {17, 0xffffffffu, 23};
  struct Event {
    uint32_t block, lane, global_old, shared_old;
  };
  Event events[128] = {};
  unsigned count = 0;
  emu::run_grid(2, 64, 12, [&] {
    const auto t = threadIdx.x, b = blockIdx.x;
    if (!t) {
      words[0] = 31;
      words[1] = 0x80ffff07u;
      words[2] = 37;
    }
    __syncthreads();
    // Fibers cannot yield between recording a lane and the two operations.
    auto& e = events[count++];
    e.block = b;
    e.lane = t;
    e.global_old = atomicAnd(control + 1, ~(1u | (1u << (8 + 8 * b + t % 8))));
    e.shared_old = atomicAnd(words + 1, ~(0x80000000u | (1u << (8 + t % 16))));
    __syncthreads();
    if (words[0] != 31 || words[1] != 7 || words[2] != 37) emu::stop("wrong shared AND or guard");
  });
  if (count != 128) return false;
  // Replay the observed order by accumulating cleared bits separately for each scope.
  uint32_t cleared = 0, local[2] = {};
  for (const auto& e : events) {
    if (e.global_old != ~cleared || e.shared_old != (0x80ffff07u & ~local[e.block])) return false;
    cleared |= 1u | (0x100u << (8 * e.block + e.lane % 8));
    local[e.block] |= 0x80000000u | (0x100u << (e.lane % 16));
  }
  return control[0] == 17 && control[1] == 0xff0000feu && control[2] == 23;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  emu::shared_region(words, sizeof words);
  if (!strcmp(mode, "scalar")) return scalar() ? 0 : 1;
  if (!strcmp(mode, "values")) {
    for (uint64_t seed : {1ull, 2ull, 3ull})
      if (!grid(seed)) return 1;
    return 0;
  }
  uint32_t weight = 7;
  const bool overlap = !strcmp(mode, "atomic_and_overlap");
  if (overlap) emu::weights(reinterpret_cast<char*>(&weight) + 3, 1);
  else emu::weights(&weight, sizeof weight);
  if (!strcmp(mode, "atomic_and_host")) atomicAnd(words, 1u);
  emu::run_grid(1, 32, 4, [&] {
    if (threadIdx.x != 7) return;
    if (!strcmp(mode, "atomic_and_null")) atomicAnd(nullptr, 1u);
    if (!strcmp(mode, "atomic_and_unaligned")) atomicAnd((uint32_t*)((char*)words + 1), 1u);
    if (!strcmp(mode, "atomic_and_guard")) atomicAnd(words + 1, ~0u);
    if (!strcmp(mode, "atomic_and_weights") || overlap) atomicAnd(&weight, 0u);
  });
  return 2;
}
