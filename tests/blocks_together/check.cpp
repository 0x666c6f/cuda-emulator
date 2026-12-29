// SPDX-License-Identifier: Apache-2.0
// Blocks of a launch that are there at once, take turns and wait for each other. Synthetic, on the CPU: no claim about the order or the time of a device.
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#include "cuda_builtins.h"

#include <cstdlib>
#include <thread>
#include <vector>

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define BX blockIdx.x
constexpr size_t kRegion = 1024 + 4096;
alignas(128) thread_local uint8_t region[kRegion];  // each host thread has its own, as `extern __shared__` arrays have
alignas(128) uint8_t common[2 * kRegion];           // all host threads have this one
#define smem ((uint32_t*)region)
void own_region() { emu::shared_region(region, kRegion); }

void expect(bool ok, const char* what) {
  if (ok) return;
  fprintf(stderr, "%s\n", what);
  _exit(1);
}
void order(const char* blocks, uint64_t seed) {
  setenv("CUDA_EMU_BLOCK_ORDER", blocks, 1);
  emu::B.rng = seed;
}

// As a kernel waits: one thread reads the count, and all go on when it is there.
void await(const uint32_t* count, uint32_t want, uint32_t* seen) {
  bool there;
  do {
    if (T == 0) *seen = *(const volatile uint32_t*)count;
    __syncthreads();
    there = *seen >= want;
    __syncthreads();
  } while (!there);
  __threadfence();
}
void announce(uint32_t* count) {
  __threadfence();
  __syncthreads();
  if (T == 0) atomicAdd(count, 1u);
}

// ---- each block keeps its own shared memory, shared variables and votes while the others run ----
void own_memory(uint32_t blocks, uint32_t together) {
  std::vector<uint32_t> sum(blocks), votes(blocks), runs(blocks);
  emu::blocks_together(together, own_region);
  emu::run_grid(blocks, 64, 256, [&] {
    __shared__ uint32_t mine[64];
    if (T == 0) runs[BX]++;
    for (uint32_t round = 0; round < 6; round++) {
      smem[T] = 1000 * BX + 64 * round + T;
      mine[T] = 7 * smem[T];
      __syncthreads();
      const uint32_t from = (T + 17) % 64, want = 1000 * BX + 64 * round + from;
      if (smem[from] != want || mine[from] != 7 * want) emu::stop("another block's shared memory");
      // Only odd blocks have a lane that says yes.
      if (__syncthreads_or(BX % 2 && T == 5) != int(BX % 2)) emu::stop("another block's vote");
      if (T == 0) votes[BX]++;
      __syncthreads();
    }
    atomicAdd(&sum[BX], smem[T] % 1000);
  });
  for (uint32_t b = 0; b < blocks; b++) expect(runs[b] == 1 && votes[b] == 6 && sum[b] % 1000 == [&] { uint32_t s = 0; for (uint32_t t = 0; t < 64; t++) s += (1000 * b + 320 + t) % 1000; return s % 1000; }(), "a block's own words");
  expect(emu::launch_count() == 1, "the number of launches");
}

// ---- a ring that waits both ways: block b takes a word from block b - 1, and gives one only when block b + 1 has taken the last ----
void both_ways(uint32_t blocks, uint32_t laps) {
  std::vector<uint32_t> full(blocks), taken(blocks), slot(blocks), got(blocks * laps);
  emu::blocks_together(blocks, own_region);
  emu::run_grid(blocks, 32, 64, [&] {
    const uint32_t before = (BX + blocks - 1) % blocks;
    for (uint32_t lap = 0; lap < laps; lap++) {
      uint32_t word = 1;  // block 0 starts the ring
      if (BX || lap) {
        await(&full[before], BX ? lap + 1 : lap, smem);
        word = slot[before];
        announce(&taken[before]);
      }
      if (T == 0) got[lap * blocks + BX] = word;
      await(&taken[BX], lap, smem);
      if (T == 0) slot[BX] = word * 1664525u + BX + 1;
      announce(&full[BX]);
    }
  });
  uint32_t word = 1;
  for (uint32_t i = 0; i < blocks * laps; i++) {
    expect(got[i] == word, "a word of the ring");
    word = word * 1664525u + i % blocks + 1;
  }
}

// ---- blocks take items of a queue: the first half of an item fills one of four places, the second half empties it ----
void queue(uint32_t blocks, uint32_t together) {
  constexpr uint32_t kPlaces = 4, kChunks = 37;
  uint32_t next = 0, full[kPlaces] = {}, free[kPlaces] = {}, place[kPlaces][32] = {}, out[kChunks][32] = {};
  emu::blocks_together(together, own_region);
  emu::run_grid(blocks, 32, 64, [&] {
    for (;;) {
      if (T == 0) smem[1] = atomicAdd(&next, 1u);
      __syncthreads();
      const uint32_t item = smem[1], chunk = item / 2, at = chunk % kPlaces, lap = chunk / kPlaces;
      __syncthreads();
      if (item >= 2 * kChunks) return;
      if (item % 2 == 0) {
        await(&free[at], lap, smem);
        place[at][T] = 100 * chunk + T;
        announce(&full[at]);
      } else {
        await(&full[at], lap + 1, smem);
        out[chunk][T] = 3 * place[at][T];
        announce(&free[at]);
      }
    }
  });
  for (uint32_t c = 0; c < kChunks; c++)
    for (uint32_t t = 0; t < 32; t++) expect(out[c][t] == 3 * (100 * c + t), "a word of the queue");
}

// ---- the order of the turns: the same for the same seed ----
std::vector<uint32_t> turns(uint32_t together, uint64_t seed) {
  std::vector<uint32_t> log;
  emu::B.rng = seed;
  emu::blocks_together(together, own_region);
  emu::run_grid(dim3(3, 2, 2), 64, 64, [&] {
    for (int i = 0; i < 4; i++) {
      log.push_back(64 * (blockIdx.x + 3 * (blockIdx.y + 2 * blockIdx.z)) + T);  // one host thread runs at a time
      if (i % 2) __syncwarp();
      else __syncthreads();
    }
  });
  return log;
}
uint32_t mixed(const std::vector<uint32_t>& log) {  // places where the next lane is of another block
  uint32_t n = 0;
  for (size_t i = 1; i < log.size(); i++) n += log[i] / 64 != log[i - 1] / 64;
  return n;
}
uint64_t digest(const std::vector<uint32_t>& log) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t v : log) h = (h ^ v) * 1099511628211ull;
  return h;
}

void wait_for(uint32_t* flag) { await(flag, 1, smem); }
}  // namespace

int main() {
  own_region();
  for (const char* blocks : {"ascending", "descending", "seeded:7", "seeded:2026"})
    for (uint64_t seed : {1ull, 2ull, 3ull}) {
      const std::string how = std::string(", ") + blocks + ", seed " + std::to_string(seed);
      for (uint32_t together : {2u, 5u, 13u, 40u})
        one("own memory, 13 blocks, " + std::to_string(together) + " at once" + how, nullptr, [&] { order(blocks, seed); own_memory(13, together); });
      for (uint32_t ring : {2u, 3u, 9u}) one("a ring of " + std::to_string(ring) + how, nullptr, [&] { order(blocks, seed); both_ways(ring, 6); });
      for (uint32_t together : {2u, 6u}) one("a queue, " + std::to_string(together) + " at once" + how, nullptr, [&] { order(blocks, seed); queue(6, together); });
    }

  one("the turns depend on the seed alone", nullptr, [] {
    const auto a = turns(5, 9), b = turns(5, 9), c = turns(5, 10);
    expect(a.size() == 12 * 64 * 4 && a == b, "the same seed, other turns");
    expect(a != c, "another seed, the same turns");
    expect(mixed(a) > 11, "the blocks do not take turns");
  });
  one("a warp instruction can pass the turn on too", nullptr, [] {
    std::vector<uint32_t> log;
    emu::blocks_together(4, own_region);
    emu::run_grid(4, 32, 0, [&] { for (int i = 0; i < 200; i++) { log.push_back(64 * BX + T); __syncwarp(); } });
    expect(mixed(log) > 3, "each block ran through");
  });
  one("the next launch gets other turns", nullptr, [] {
    std::vector<uint32_t> log[2];
    emu::blocks_together(4, own_region);
    for (auto& l : log) emu::run_grid(4, 32, 0, [&] { for (int i = 0; i < 20; i++) { if (T == 0) l.push_back(64 * BX); __syncthreads(); } });
    expect(log[0] != log[1], "the same turns");
  });
  one("one at a time is the default", nullptr, [] {
    emu::B.rng = 9;
    const auto off = turns(1, 9), none = turns(0, 9);
    expect(off == none && mixed(off) == 11, "one block after the other");
    // The lanes of a launch of the emulator before it had blocks side by side.
    expect(digest(off) == 18415053738508720387ull, "another order than before");
    expect(emu::B.rng == 13161823585460962952ull, "another random state than before");
    turns(5, 9);
    expect(turns(1, 9) == off, "blocks side by side change a later launch");
  });
  one("two host threads, each with blocks side by side", nullptr, [] {
    std::thread other([] { emu::B.rng = 5; own_region(); both_ways(4, 5); });
    both_ways(5, 4);
    other.join();
  });
  one("launches one behind the other, with other sizes", nullptr, [] {
    both_ways(4, 3);
    emu::run_grid(2, 1024, 1024, [] { smem[T % 256] = T; __syncthreads(); });
    emu::blocks_together(1);
    emu::run_grid(3, 32, 128, [] { smem[T] = BX; __syncthreads(); if (smem[31 - T] != BX) emu::stop("wrong"); });
    expect(emu::launch_count() == 3, "the number of launches");
  });
  one("ready() sets what the kernel reads of its host thread", nullptr, [] {
    static thread_local uint32_t mode = 0;
    uint32_t seen = 0;
    emu::blocks_together(4, [] { own_region(); mode = 6; });
    emu::run_grid(8, 32, 0, [&] { if (T == 0) atomicAdd(&seen, mode); });
    expect(seen == 48 && mode == 0, "the mode");
  });
  one("a kernel sees the launch count and the read-only weights", nullptr, [] {
    static const uint32_t weight[4] = {3, 4, 5, 6};
    uint32_t sum = 0;
    emu::weights(weight, sizeof weight);
    emu::blocks_together(3, own_region);
    emu::run_grid(4, 32, 0, [&] {
      if (emu::launch_count() != 1 || !emu::launching()) emu::stop("not the count of the launch");
      if (T == 0) atomicAdd(&sum, __ldg(weight + BX));
    });
    expect(sum == 18, "the weights");
  });

  const char kLimit[] = "no block of the launch ended within the limit of turns: blocks wait for each other in a cycle";
  one("a cycle of two", kLimit, [] {
    uint32_t flag[2] = {};
    emu::blocks_together(2, own_region, 2000);
    emu::run_grid(2, 32, 64, [&] { wait_for(&flag[1 - BX]); announce(&flag[BX]); });
  });
  one("a cycle beside blocks that end", kLimit, [] {
    uint32_t flag[3] = {};
    emu::blocks_together(4, own_region, 2000);
    emu::run_grid(9, 32, 64, [&] { if (BX < 3) { wait_for(&flag[(BX + 1) % 3]); announce(&flag[BX]); } });
  });
  one("a wait for a block that has no place", kLimit, [] {
    uint32_t flag = 0;
    emu::blocks_together(2, own_region, 2000);
    emu::run_grid(3, 32, 64, [&] { if (BX < 2) wait_for(&flag); else announce(&flag); });
  });
  one("a block order that gives it a place", nullptr, [] {
    uint32_t flag = 0;
    order("descending", 1);
    emu::blocks_together(2, own_region, 2000);
    emu::run_grid(3, 32, 64, [&] { if (BX < 2) wait_for(&flag); else announce(&flag); });
  });
  one("the same with a place", nullptr, [] {
    uint32_t flag = 0;
    emu::blocks_together(3, own_region, 2000);
    emu::run_grid(3, 32, 64, [&] { if (BX < 2) wait_for(&flag); else announce(&flag); });
  });
  one("one block alone that waits for ever", kLimit, [] {
    uint32_t flag = 0;
    emu::blocks_together(2, own_region, 2000);
    emu::run_grid(1, 32, 64, [&] { wait_for(&flag); });
  });
  one("a limit counts from the last block that ended", nullptr, [] {
    emu::blocks_together(2, own_region, 60);
    emu::run_grid(40, 32, 64, [] { for (int i = 0; i < 5; i++) __syncthreads(); });  // 200 barriers, and at most 10 without an end
  });

  one("a block's stop names it", "here (block 2.0.0, thread 40, warp 1, lane 8)", [] {
    emu::blocks_together(4, own_region);
    emu::run_grid(4, 64, 64, [] { __syncthreads(); if (BX == 2 && T == 40) emu::stop("here"); __syncthreads(); });
  });
  one("a write past a block's shared memory", "a write past the block's shared memory (block 1.0.0", [] {
    emu::blocks_together(3, own_region);
    emu::run_grid(3, 32, 64, [] { if (BX == 1 && T == 3) smem[16] = 1; });
  });
  one("one region for two blocks", "two blocks have the same shared region", [] {
    emu::blocks_together(2, [] { emu::shared_region(common, kRegion); });
    emu::run_grid(2, 32, 64, [] {});
  });
  one("two regions that overlap in the guard", "two blocks have the same shared region", [] {
    static uint32_t n = 0;
    emu::blocks_together(2, [] { emu::shared_region(common + 4096 * n++, kRegion); });
    emu::run_grid(2, 32, 64, [] {});
  });
  one("two regions side by side", nullptr, [] {
    static uint32_t n = 0;
    emu::blocks_together(2, [] { emu::shared_region(common + (4096 + 64) * n++, 4096 + 64); });
    emu::run_grid(2, 32, 64, [] {});
  });
  one("no region", "ready() of emu::blocks_together gave this host thread no shared region", [] {
    emu::blocks_together(2, [] {});
    emu::run_grid(2, 32, 64, [] {});
  });
  one("a region that is too small", "the test's shared region is too small", [] {
    emu::blocks_together(2, own_region);
    emu::run_grid(2, 32, 1028, [] {});
  });
  one("no ready()", "emu::blocks_together needs a ready()", [] { emu::blocks_together(2); });
  one("no turns", "emu::blocks_together needs a limit of at least one turn", [] { emu::blocks_together(2, own_region, 0); });
  one("too many", "more than 256 blocks side by side", [] { emu::blocks_together(257, own_region); });
  one("the setting inside a kernel", "emu::blocks_together inside a kernel", [] {
    emu::run_grid(1, 32, 0, [] { emu::blocks_together(1); });
  });
  one("the setting inside a kernel of blocks side by side", "emu::blocks_together inside a kernel", [] {
    emu::blocks_together(2, own_region);
    emu::run_grid(2, 32, 0, [] { emu::blocks_together(1); });
  });
  one("a launch inside a kernel of blocks side by side", "a launch from inside a kernel", [] {
    emu::blocks_together(2, own_region);
    emu::run_grid(2, 32, 0, [] { emu::run_grid(1, 32, 0, [] {}); });
  });
  one("a launch inside ready()", "a launch from inside a kernel", [] {
    emu::blocks_together(2, [] { own_region(); emu::run_grid(1, 32, 0, [] {}); });
    emu::run_grid(2, 32, 0, [] {});
  });
  one("an empty grid", "a launch of an empty grid", [] { emu::blocks_together(2, own_region); emu::run_grid(0, 32, 0, [] {}); });
  return told();
}
