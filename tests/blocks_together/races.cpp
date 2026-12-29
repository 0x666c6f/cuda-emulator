// SPDX-License-Identifier: Apache-2.0
// The race check with blocks side by side: what is a race between blocks that wait for each other. Synthetic, on the CPU.
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "shared_races.h"

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define ME blockIdx.x
#define N gridDim.x
constexpr uint32_t kLaps = 2;
alignas(128) thread_local uint8_t region[8192];
#define S32 ((uint32_t*)region)
alignas(256) uint32_t data[256];
alignas(256) uint32_t flag[64];
volatile uint32_t counted;  // not registered, so the check knows nothing of it
volatile uint32_t sink;
const char kRace[] = "a data race in global memory";

uint32_t look(const uint32_t* p) { return *(const volatile uint32_t*)p; }
void none() {}
typedef void (*Fence)();

// All lanes of the block. One lane looks until the flag is there, and other blocks go on at the barrier.
void wait_for(const uint32_t* p, uint32_t want) {
  for (;;) {
    if (!T) S32[0] = look(p);
    __syncthreads();
    const bool there = S32[0] == want;
    __syncthreads();
    if (there) return;
  }
}
// The turn goes round all blocks, some laps. Each block reads what the one before it wrote and writes for the next.
template <Fence Behind, Fence Before>
void ring() {
  for (uint32_t lap = 0; lap < kLaps; lap++) {
    const uint32_t turn = lap * N + ME;
    wait_for(flag, turn);
    Behind();
    if (data[T] != (turn ? turn - 1 + T : 0)) emu::stop("the value of another turn");
    __syncthreads();
    data[T] = turn + T;
    Before();
    __syncthreads();
    if (!T) atomicAdd(flag, 1u);
  }
}
// The first fence of the first lap alone is there.
void first_lap() { if (look(flag) < N) __threadfence(); }

// A chain with fewer blocks at once than there are: a block starts when one has ended.
void chain() {
  wait_for(flag, ME);
  __threadfence();
  if (data[T] != ME) emu::stop("the value of another turn");
  __syncthreads();
  data[T]++;
  __threadfence();
  __syncthreads();
  if (!T) atomicAdd(flag, 1u);
}
// One lane of each block writes, passes a block fence and counts. A lane of another warp looks once, when all blocks have counted, so
// what it sees is another block's update, behind the one of its own block.
template <Fence Behind>
void own_block() {
  if (T == 0) {
    data[ME] = 7;
    __threadfence_block();
    atomicAdd(flag, 1u);
    counted = counted + 1;
  }
  if (T >= 32) {
    while (counted != N) __syncwarp();
    if (T == 40) {
      sink = look(flag);
      Behind();
      sink = data[ME];
    }
  }
}
// Both read, one after the other, and then the first one writes. Its own read is no answer for the other's.
void read_by_both() {
  if (ME > 1) return;
  if (ME) wait_for(flag, 1);
  if (!T) sink = data[0], atomicAdd(flag, 1u);
  __syncthreads();
  if (!ME) wait_for(flag, 2);
  if (!ME && !T) data[0] = 1;
}
// The first writes a page, then the second one writes elsewhere in it, and then the first one copies that. It is one barrier further than
// the second one ever is, so that the two are not in a phase of the same number.
template <Fence Behind, Fence Before, Fence Late = none>
void copy_of_both() {
  if (ME > 1) return;
  if (!ME) {
    if (!T) data[0] = 1, atomicAdd(flag, 1u);
    wait_for(flag, 2);
    __syncthreads();
    Behind();
    if (T == 5) emu::copy_async(S32 + 64, data + 16, 16), Late();
    __syncthreads();
    if (T == 5) emu::copies_commit(), emu::copies_wait<0>();
    __syncthreads();
  } else {
    wait_for(flag, 1);
    if (T == 9) {
      for (int i = 0; i < 4; i++) data[16 + i] = 7;
      Before();
      atomicAdd(flag, 1u);
    }
  }
}

struct Case {
  const char* name;
  const char* error;
  void (*kernel)();
} const kCases[] = {
    {"a ring", nullptr, ring<__threadfence, __threadfence>},
    {"a ring without the fence behind the wait", kRace, ring<none, __threadfence>},
    {"a ring without the fence before the count", kRace, ring<__threadfence, none>},
    {"a ring without fences", kRace, ring<none, none>},
    {"a ring with a block fence behind the wait", kRace, ring<__threadfence_block, __threadfence>},
    {"a ring with a block fence before the count", kRace, ring<__threadfence, __threadfence_block>},
    {"a ring with the fence behind the wait in the first lap alone", kRace, ring<first_lap, __threadfence>},
    {"a chain", nullptr, chain},
    {"a block fence, and updates of other blocks between", nullptr, own_block<__threadfence_block>},
    {"the same without the fence of the reader", kRace, own_block<none>},
    {"a write behind two reads, one of another block", kRace, read_by_both},
    {"a copy of what another block wrote", nullptr, copy_of_both<__threadfence, __threadfence>},
    {"the same without the fence before the copy", kRace, copy_of_both<none, __threadfence>},
    {"the same with that fence behind the start of the copy", kRace, copy_of_both<none, __threadfence, __threadfence>},
};
}  // namespace

// `races 48` takes 48 blocks at once instead of 2, 5 and 16.
int main(int argc, char** argv) {
  const std::vector<uint32_t> together = argc > 1 ? std::vector<uint32_t>{uint32_t(atoi(argv[1]))} : std::vector<uint32_t>{2, 5, 16};
  const auto own = [] { emu::shared_region(region, sizeof region); };
  own();
  emu::register_global_memory(data, sizeof data);
  emu::register_global_memory(flag, sizeof flag);
  const auto run = [](uint32_t blocks, void (*kernel)()) {
    memset(data, 0, sizeof data);
    memset(flag, 0, sizeof flag);
    counted = 0;
    emu::run_grid(blocks, 64, 1024, kernel);
  };
  for (uint32_t blocks : together)
    for (uint64_t seed : {1ull, 2ull, 3ull})
      for (const Case& c : kCases)
        one(std::string(c.name) + ", blocks " + std::to_string(blocks) + ", seed " + std::to_string(seed), c.error, [&] {
          emu::B.rng = seed;
          setenv("CUDA_EMU_WARP_ORDER", ("interleaved:" + std::to_string(seed)).c_str(), 1);  // a warp waits for another one of its block
          emu::blocks_together(blocks, own);
          run(c.kernel == chain ? 2 * blocks + 1 : blocks, c.kernel);
        });
  one("one block after the other, before and behind", nullptr, [&] {
    run(5, chain);
    emu::blocks_together(5, own);
    run(5, ring<__threadfence, __threadfence>);
    const uint64_t checked = emu::global_accesses_checked();
    if (checked < 5u * 64u * kLaps * 2u) emu::stop("the accesses of the blocks are not counted");
    run(5, ring<__threadfence, __threadfence>);
    emu::blocks_together(1);
    run(5, chain);
  });
  one("a race one block after the other, behind blocks side by side", kRace, [&] {
    emu::blocks_together(5, own);
    run(5, ring<__threadfence, __threadfence>);
    emu::blocks_together(1);
    run(2, [] { if (T == ME) data[0] = 1; });
  });
  one("a race with blocks that a launch before has published", kRace, [&] {
    emu::blocks_together(5, own);
    run(5, ring<__threadfence, __threadfence>);
    run(5, ring<none, __threadfence>);
  });
  one("a shared region in registered memory", "global memory registration overlaps the shared memory region", [&] {
    static uint8_t both[2][8192];
    static int next = 0;
    emu::register_global_memory(both[1], sizeof both[1]);
    emu::blocks_together(2, [] { emu::shared_region(both[next++], sizeof both[0]); });
    run(2, chain);
  });
  return told();
}
