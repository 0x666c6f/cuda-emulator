// SPDX-License-Identifier: Apache-2.0
// What stops, and what the race check says about mbarriers and the copies they track. Synthetic, on the CPU: no claim about a device's order or time.
#define CUDA_EMU_ENABLE_ADDRESS_SPACES
#define CUDA_EMU_ENABLE_CLOCK
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ENABLE_ACTIVEMASK
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "shared_races.h"
#include <cuda_pipeline.h>

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
using nvcuda::experimental::awbarrier;
using nvcuda::experimental::pipeline;
alignas(256) thread_local uint8_t smem[8192];
alignas(256) uint32_t g[256];
volatile uint32_t sink;
#define BAR ((__mbarrier_t*)smem)
#define BUF ((uint32_t*)(smem + 64))
#define FLAG ((volatile uint32_t*)(smem + 1024))
void until(__mbarrier_t* b, bool phase) { while (!__mbarrier_try_wait_parity(b, phase, 100)) {} }
void start(uint32_t count, uint32_t bars = 1) {
  if (!T) for (uint32_t i = 0; i < bars; ++i) __mbarrier_init(BAR + i, count);
  __syncthreads();
}
void want(bool right) { if (!right) emu::stop("a wrong value"); }
/* Lane 0 copies 12 bytes and lane 1 copies 16, tracked by a barrier each, and both end. A barrier of its own gives lane 5 a turn behind that. */
void ended() {
  if (!T) for (uint32_t i = 0; i < 12; ++i) BUF[i] = 77;
  start(1, 2);
  if (T < 2) {
    __pipeline_memcpy_async(BUF + 4 * T, g + 4 * T, T ? 16 : 8);
    if (!T) __pipeline_memcpy_async(BUF + 2, g + 2, 4);
    __pipeline_arrive_on(BAR + T);
    __mbarrier_arrive(BAR + T);
  }
  if (T < 2 || T == 5) __syncwarp(0x23u);
  if (T == 5) __syncwarp(0x20u);
}
/* Waits for the copy of lane 1, and looks at its barrier for the phase behind that, which does not end. */
void other() {
  until(BAR + 1, 0);
  for (uint32_t i = 0; i < 16; ++i) want(!__mbarrier_test_wait_parity(BAR + 1, 1));
}
/* Lane 0 of the first warp and lane 8 of the second. */
#define A (T == 0)
#define B_ (T == 40)
#define RUN2(...) [] { emu::run_grid(1, 64, 2048, [] { __VA_ARGS__; }); }
const char kShared[] = "a data race in shared memory", kGlobal[] = "a data race in global memory", kEarly[] = "*of the destination of a cp.async in flight";
const char kStuck[] = "*what they wait for never comes";
}  // namespace

int main() {
  emu::shared_region(smem, sizeof smem);
  emu::register_global_memory(g, sizeof g);
  for (int i = 0; i < 256; ++i) g[i] = 1000 + i;

  // What PTX leaves undefined, and what no device could do, stops with its reason.
  one("an arrival at no barrier", "*that __mbarrier_init has not set up", RUN2(if (A) __mbarrier_arrive(BAR)));
  one("a wait at no barrier", "*that __mbarrier_init has not set up", RUN2(if (A) __mbarrier_test_wait_parity(BAR, 0)));
  one("a barrier set up twice", "*has not made invalid", RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_init(BAR, 1)));
  one("a barrier set up again", nullptr, RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_inval(BAR), __mbarrier_init(BAR, 2)));
  one("an arrival at an invalid barrier", "*that is invalid again", RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_inval(BAR), __mbarrier_arrive(BAR)));
  one("a barrier for none", "*a count from 1 to 1048575", RUN2(if (A) __mbarrier_init(BAR, 0)));
  one("a barrier for the most", nullptr, RUN2(if (A) __mbarrier_init(BAR, 1048575)));
  one("a barrier for too many", "*a count from 1 to 1048575", RUN2(if (A) __mbarrier_init(BAR, 1048576)));
  one("a barrier not aligned", "*outside shared memory or not aligned", RUN2(if (A) __mbarrier_init((__mbarrier_t*)(smem + 4), 1)));
  one("a barrier in global memory", "*outside shared memory or not aligned", RUN2(if (A) __mbarrier_init((__mbarrier_t*)g, 1)));
  one("a barrier behind the launch's memory", "*outside shared memory or not aligned", RUN2(if (A) __mbarrier_init((__mbarrier_t*)(smem + 2048), 1)));
  one("a barrier written over", "*has written over an mbarrier", RUN2(if (A) __mbarrier_init(BAR, 1), *(volatile uint64_t*)BAR = 5, __mbarrier_arrive(BAR)));
  one("an arrival before the last phase was seen", "*before a wait has seen", RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_arrive(BAR), __mbarrier_arrive(BAR)));
  one("an arrival after a wait that could not see it", "*before a wait has seen", RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_arrive(BAR), __mbarrier_test_wait_parity(BAR, 1), __mbarrier_arrive(BAR)));
  one("an arrival after the end of the barrier beside it was seen", "*before a wait has seen", RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_init(BAR + 1, 1), __mbarrier_arrive(BAR), __mbarrier_arrive(BAR + 1), want(__mbarrier_test_wait_parity(BAR + 1, 0)), __mbarrier_arrive(BAR)));
  one("an arrival after the last phase was seen", nullptr, RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_arrive(BAR), want(__mbarrier_test_wait_parity(BAR, 0)), __mbarrier_arrive(BAR)));
  one("copies that arrive before the last phase was seen", "*before a wait has seen", RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_arrive(BAR), __pipeline_arrive_on(BAR)));
  one("an arrival when all have left", "*that expects none", RUN2(if (A) __mbarrier_init(BAR, 1), __mbarrier_arrive_and_drop(BAR), want(__mbarrier_test_wait_parity(BAR, 0)), __mbarrier_arrive(BAR)));
  one("one more copy than arrivals fit", "*more than 1048575 arrivals", RUN2(if (A) __mbarrier_init(BAR, 1048575), __pipeline_arrive_on(BAR)));
  one("a barrier made invalid with a copy on its way", "*still tracks a cp.async", RUN2(if (A) __mbarrier_init(BAR, 1), __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_inval(BAR)));
  one("a barrier outside a kernel", "*outside a running lane", [] { __mbarrier_init(BAR, 1); });
  one("the clock outside a kernel", "*outside a running lane", [] { sink = uint32_t(clock64()); });
  one("a sleep outside a kernel", "*outside a running lane", [] { __nanosleep(5); });
  one("a wait outside a kernel", "*outside a running lane", [] { emu::look_again(); });
  one("a question about local memory outside a kernel", "*outside a running lane", [] { sink = __isLocal(g); });
  one("a copy of 5 bytes", "*copies 4, 8 or 16 bytes", RUN2(if (A) __pipeline_memcpy_async(BUF, g, 5)));
  one("a copy with 17 zeros", "*fills more bytes", RUN2(if (A) __pipeline_memcpy_async(BUF, g, 16, 17)));
  one("a copy to where it is not aligned", "*or not aligned", RUN2(if (A) __pipeline_memcpy_async(BUF + 1, g, 8)));
  one("a copy from where it is not aligned", "*the source is not aligned", RUN2(if (A) __pipeline_memcpy_async(BUF, g + 1, 8)));
  one("a copy that nobody waits for", "*it never waited for", RUN2(if (A) __pipeline_memcpy_async(BUF, g, 8), __pipeline_commit()));
  one("a tracked copy, and one that nobody waits for", "*it never waited for", RUN2(if (A) __mbarrier_init(BAR, 1), __pipeline_memcpy_async(BUF, g, 8), __pipeline_arrive_on(BAR), __pipeline_memcpy_async(BUF + 4, g, 8)));
  one("a tracked copy that nobody waits for", nullptr, RUN2(if (A) __mbarrier_init(BAR, 1), __pipeline_memcpy_async(BUF, g, 8), __pipeline_arrive_on(BAR)));

  for (const char* order : {"ascending", "descending", "seeded:3", "interleaved:4"}) {
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    const auto say = [&](const char* name) { return std::string(name) + ", " + order; };
    // Waits.
    one(say("a wait for one that never arrives"), kStuck, RUN2(start(2); if (A) __mbarrier_arrive(BAR); if (B_) until(BAR, 0)));
    one(say("a sleep for a flag that nobody sets"), kStuck, RUN2(if (A) while (!g[0]) __nanosleep(1); if (B_) while (FLAG[0] != 1) __nanosleep(1)));
    one(say("a flag in the block"), nullptr, RUN2(if (!T) FLAG[0] = 0; __syncthreads(); if (A) atomicExch((unsigned*)FLAG, 1u); if (B_) while (FLAG[0] != 1) __nanosleep(1)));
    one(say("a wait for a lane of the same warp"), nullptr, RUN2(start(1); if (T == 3) until(BAR, 0); if (T == 9) __mbarrier_arrive(BAR)));
    one(say("a wait while the other lanes are at a shuffle"), nullptr, RUN2(start(1); if (B_) __mbarrier_arrive(BAR); if (A) until(BAR, 0); __shfl_xor_sync(~0u, T, 1)));
    one(say("a wait for what comes behind a shuffle of the warp"), kStuck, RUN2(start(1); if (A) until(BAR, 0); __shfl_xor_sync(~0u, T, 1); if (T == 1) __mbarrier_arrive(BAR)));
    one(say("a wait for what comes behind an active mask"), nullptr, RUN2(start(1); if (A) until(BAR, 0); else if (T < 32) { sink = __activemask(); if (T == 1) __mbarrier_arrive(BAR); }));
    one(say("a wait while another warp is at a block barrier"), nullptr, RUN2(start(1); if (T == 1) __mbarrier_arrive(BAR); if (T < 32) until(BAR, 0); __syncthreads()));
    one(say("a wait for what comes behind a block barrier"), kStuck, RUN2(start(1); if (T < 32) until(BAR, 0); __syncthreads(); if (T == 40) __mbarrier_arrive(BAR)));
    one(say("a timed wait comes back"), nullptr, RUN2(start(2); if (A) { awbarrier& b = *(awbarrier*)BAR; want(!b.timed_wait(b.arrive(), 500)); }));
    one(say("the clock goes up over a sleep"), nullptr, RUN2(const long long c = clock64(); __nanosleep(700); want(clock64() - c >= 700)));

    // Plain memory. An arrival is behind what the lane did, and a wait that sees the end of the phase is before what comes next.
    one(say("written, arrived, waited, read"), nullptr, RUN2(start(1); if (A) BUF[0] = 7, __mbarrier_arrive(BAR); if (B_) until(BAR, 0), want(BUF[0] == 7)));
    one(say("the same in global memory"), nullptr, RUN2(start(1); if (A) g[0] = 7, __mbarrier_arrive(BAR); if (B_) until(BAR, 0), want(g[0] == 7)));
    one(say("the same by a token and __mbarrier_test_wait"), nullptr, RUN2(start(2); if (A) BUF[0] = 7, __mbarrier_arrive(BAR); if (B_) { const auto t = __mbarrier_arrive(BAR); while (!__mbarrier_test_wait(BAR, t)) {} want(BUF[0] == 7); }));
    one(say("read without a wait"), kShared, RUN2(start(1); if (A) BUF[0] = 7, __mbarrier_arrive(BAR); if (B_) sink = BUF[0]));
    one(say("read after a wait for the phase before"), kShared, RUN2(start(1); if (A) BUF[0] = 7, __mbarrier_arrive(BAR); if (B_) __mbarrier_test_wait_parity(BAR, 1), sink = BUF[0]));
    one(say("written behind the arrival"), kShared, RUN2(start(1); if (A) __mbarrier_arrive(BAR), BUF[0] = 7; if (B_) until(BAR, 0), sink = BUF[0]));
    one(say("written over after the reader's wait"), kShared, RUN2(start(2); if (A || B_) __mbarrier_arrive(BAR), until(BAR, 0); if (A) BUF[0] = 7; if (B_) sink = BUF[0]));
    one(say("written over after the reader's arrival"), nullptr, RUN2(start(1); if (!T) BUF[0] = 1; __syncthreads(); if (B_) sink = BUF[0], __mbarrier_arrive(BAR); if (A) until(BAR, 0), BUF[0] = 7));
    one(say("two barriers, and the wait is at the other one"), kShared, RUN2(start(1, 2); if (A) BUF[0] = 7, __mbarrier_arrive(BAR); if (T == 1) __mbarrier_arrive(BAR + 1); if (B_) until(BAR + 1, 0), sink = BUF[0]));
    one(say("through a third lane and two barriers"), nullptr, RUN2(start(1, 2); if (A) BUF[0] = 7, __mbarrier_arrive(BAR); if (T == 33) until(BAR, 0), __mbarrier_arrive(BAR + 1); if (B_) until(BAR + 1, 0), want(BUF[0] == 7)));
    one(say("only one of two writers arrived"), kShared, RUN2(start(1); if (A) BUF[0] = 7, __mbarrier_arrive(BAR); if (T == 1) BUF[1] = 7; if (B_) until(BAR, 0), sink = BUF[0] + BUF[1]));
    one(say("a lane that left is before the next phase too"), nullptr, RUN2(start(2); if (A) BUF[0] = 7, __mbarrier_arrive_and_drop(BAR);
      if (B_) { __mbarrier_arrive(BAR); until(BAR, 0); __mbarrier_arrive(BAR); until(BAR, 1); want(BUF[0] == 7); }));

    // The word itself.
    one(say("a plain read of a barrier"), kShared, RUN2(start(1); if (A) __mbarrier_arrive(BAR); if (B_) sink = uint32_t(*(volatile uint32_t*)BAR)));
    one(say("a barrier made invalid behind a block barrier"), nullptr, RUN2(start(1); if (A) __mbarrier_arrive(BAR); until(BAR, 0); __syncthreads(); if (A) __mbarrier_inval(BAR); __syncthreads(); if (B_) BUF[0] = *(uint32_t*)BAR));

    // Copies.
    one(say("copied, tracked, waited, read"), nullptr, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); if (B_ || A) until(BAR, 0), want(BUF[3] == 1003)));
    one(say("the same with zeros"), nullptr, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16, 8), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); if (B_ || A) until(BAR, 0), want(BUF[1] == 1001 && !BUF[2] && !BUF[3])));
    one(say("the arrival is another lane's"), nullptr, RUN2(start(2); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); if (B_) __mbarrier_arrive(BAR), until(BAR, 0), want(BUF[3] == 1003)));
    one(say("the copier reads without a wait"), kEarly, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), sink = BUF[0], __mbarrier_arrive(BAR), until(BAR, 0)));
    one(say("the copier reads before it is tracked"), kEarly, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), sink = BUF[0], __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR), until(BAR, 0)));
    one(say("another lane reads without a wait"), kShared, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); if (B_) sink = BUF[0]));
    one(say("another lane reads behind a block barrier alone"), kEarly, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); __syncthreads(); if (B_) sink = BUF[0]));
    // Only the copy arrives for lane 0. The flag, a relaxed atomic, lets the other lane arrive after it and orders nothing else.
    one(say("the copier itself does not arrive"), nullptr, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), atomicExch((unsigned*)FLAG, 1u);
      if (B_) { while (FLAG[0] != 1) __nanosleep(1); __mbarrier_arrive(BAR); until(BAR, 0); want(BUF[3] == 1003); }));
    one(say("a store before the copy is not tracked with it"), kShared, RUN2(start(1); if (A) BUF[8] = 1, __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), atomicExch((unsigned*)FLAG, 1u);
      if (B_) { while (FLAG[0] != 1) __nanosleep(1); __mbarrier_arrive(BAR); until(BAR, 0); sink = BUF[8]; }));
    one(say("a second barrier has the copies of the first too"), nullptr, RUN2(start(1, 2); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR), __pipeline_memcpy_async(BUF + 4, g, 16), __pipeline_arrive_on(BAR + 1), __mbarrier_arrive(BAR + 1);
      if (B_) until(BAR + 1, 0), want(BUF[3] == 1003 && BUF[7] == 1003)));
    one(say("the first barrier has not those of the second"), kShared, RUN2(start(1, 2); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR), __pipeline_memcpy_async(BUF + 4, g, 16), __pipeline_arrive_on(BAR + 1), __mbarrier_arrive(BAR + 1);
      if (B_) until(BAR, 0), sink = BUF[4]));
    one(say("a wait for the group of a tracked copy"), nullptr, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __pipeline_commit(), __pipeline_wait_prior(0), want(BUF[3] == 1003), __mbarrier_arrive(BAR), until(BAR, 0)));
    one(say("the source changes behind the wait"), nullptr, RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); if (B_) until(BAR, 0), g[0] = 5));
    one(say("the source changes without a wait"), "*global memory", RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); if (B_) g[0] = 5));
    one(say("the source changes behind a block barrier alone"), "*changes the source of a cp.async in flight", RUN2(start(1); if (A) __pipeline_memcpy_async(BUF, g, 16), __pipeline_arrive_on(BAR), __mbarrier_arrive(BAR); __syncthreads(); if (B_) g[0] = 5));
    // Each of two copies has a barrier of its own, and the lanes that made them have ended. A wait brings only the copy of its barrier, however often a lane looks there.
    one(say("two copiers have ended, a wait for each"), nullptr, RUN2(ended(); if (T == 5) other(), want(BUF[3] == 77 && BUF[4] == 1004 && BUF[7] == 1007 && BUF[8] == 77), until(BAR, 0), want(BUF[0] == 1000 && BUF[2] == 1002)));
    one(say("two copiers have ended, read after the wait for the other one"), kEarly, RUN2(ended(); if (T == 5) other(), sink = BUF[0], until(BAR, 0)));
    one(say("two copiers have ended, the source changes after the wait for the other one"), "*changes the source of a cp.async in flight", RUN2(ended(); if (T == 5) other(), g[0] = 5, until(BAR, 0)));
    one(say("a buffer used again after all have read it"), nullptr, RUN2(start(64); pipeline pipe; awbarrier& b = *(awbarrier*)BAR; for (uint32_t r = 0; r < 6; ++r) {
      if (!T) nvcuda::experimental::memcpy_async(*(uint4*)BUF, *(const uint4*)(g + 4 * r), pipe), pipe.arrive_on(b);
      b.arrive_and_wait(); want(BUF[1] == 1001 + 4 * r); b.arrive_and_wait(); }));
    one(say("a buffer used again too early"), kShared, RUN2(start(64); pipeline pipe; awbarrier& b = *(awbarrier*)BAR; for (uint32_t r = 0; r < 6; ++r) {
      if (!T) nvcuda::experimental::memcpy_async(*(uint4*)BUF, *(const uint4*)(g + 4 * r), pipe), pipe.arrive_on(b);
      b.arrive_and_wait(); sink = BUF[1]; }));
    one(say("pipe.wait(batch) leaves the batch in flight"), kEarly, RUN2(if (A) { pipeline pipe; nvcuda::experimental::memcpy_async(*(uint4*)BUF, *(const uint4*)g, pipe); pipe.wait(pipe.commit()); sink = BUF[0]; pipe.wait_prior<0>(); }));
    one(say("a block waits by sleeping for another one"), nullptr, [] {
      static uint32_t flag[2];
      memset(flag, 0, sizeof flag);
      emu::blocks_together(2, [] { emu::shared_region(smem, sizeof smem); });
      emu::run_grid(2, 32, 2048, [] { if (!T) { *(volatile uint32_t*)&flag[blockIdx.x] = 1; while (!*(volatile uint32_t*)&flag[1 - blockIdx.x]) __nanosleep(10); } });
    });
  }
  // A lane that waits, and a barrier of the cluster that other warps are at. What it waits for comes behind that barrier, in its own block or in the next one.
  for (const char* order : {"legacy", "ascending", "descending", "seeded:3", "interleaved:4"})
    for (uint32_t blocks : {1u, 2u, 5u}) {
      setenv("CUDA_EMU_WARP_ORDER", order, 1);
      const auto cluster = [&](const char* name, const char* error, void (*kernel)(), uint64_t limit = 1000000) {
        one(std::string(name) + ", " + order + ", " + std::to_string(blocks) + " blocks", error, [&] {
          if (blocks > 1) emu::blocks_together(blocks, [] { emu::shared_region(smem, sizeof smem); }, limit);
          emu::run_grid(blocks, 64, dim3(blocks), 2048, kernel);
        });
      };
      cluster("a flag that nobody sets, and the cluster's barrier", blocks > 1 ? "no block of the launch ended within the limit of turns" : kStuck, [] {
        __cluster_barrier_arrive();
        if (A) while (FLAG[0] != 1) __nanosleep(1);
        __cluster_barrier_wait();
      }, 20000);
      cluster("a flag of the other warp behind the cluster's barrier", nullptr, [] {
        __cluster_barrier_arrive();
        if (T < 32) { if (A) while (FLAG[0] != 1) __nanosleep(1); __cluster_barrier_wait(); }
        else { __cluster_barrier_wait(); if (B_) atomicExch((unsigned*)FLAG, 1u); }
      });
      cluster("the same flag in the next block", nullptr, [] {
        __cluster_barrier_arrive();
        if (T < 32) { if (A) while (FLAG[0] != 1) __nanosleep(1); __cluster_barrier_wait(); }
        else { __cluster_barrier_wait(); if (B_) atomicExch((unsigned*)__cluster_map_shared_rank((void*)FLAG, (__clusterRelativeBlockRank() + 1) % __clusterSizeInBlocks()), 1u); }
      });
      cluster("an mbarrier behind the cluster's barrier", nullptr, [] {
        start(1);
        __cluster_barrier_arrive();
        if (T < 32) { if (A) until(BAR, 0), want(BUF[0] == 7); __cluster_barrier_wait(); }
        else { __cluster_barrier_wait(); if (B_) BUF[0] = 7, __mbarrier_arrive(BAR); }
      });
    }
  setenv("CUDA_EMU_WARP_ORDER", "descending", 1);
  one("a barrier made invalid while a lane may still wait", kShared, RUN2(start(1); if (A) __mbarrier_arrive(BAR), until(BAR, 0), __mbarrier_inval(BAR); if (B_) __mbarrier_test_wait_parity(BAR, 1)));
  return told();
}
