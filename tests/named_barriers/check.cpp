// SPDX-License-Identifier: Apache-2.0
// Named barriers: the kernels of kernels.h against a GB10's words, and what must stop. Each is a process of its own. Built in one of three ways:
//   (nothing)             the emulator with CUDA_EMU_ENABLE_NAMED_BARRIERS
//   -DREFERENCE           reference.h, without the emulator
//   -DAS_SYNCTHREADS      the emulator, and __syncthreads() in place of every named barrier: what a port would do today
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>
#ifdef REFERENCE
#include "reference.h"
alignas(16) uint32_t smem[1024];
#define LAUNCH(blocks, ...) reference::launch(blocks, [&] { __VA_ARGS__; })
#else
#define CUDA_EMU_ENABLE_NAMED_BARRIERS
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
#ifdef AS_SYNCTHREADS
#define __barrier_sync(id) ((void)(id), __syncthreads())
#define __barrier_sync_count(id, count) ((void)(id), (void)(count), __syncthreads())
#endif
alignas(16) thread_local uint32_t smem[2048];
#define LAUNCH(blocks, ...) emu::shared_region(smem, sizeof smem), emu::run_grid(blocks, 128, 4096, [&] { __VA_ARGS__; })
#endif
#include "golden.h"
#include "kernels.h"

static uint32_t out[kBlocks * kThreads];
[[maybe_unused]] static uint32_t global[4];  // the latter for the race cases
[[maybe_unused]] static volatile uint32_t sink;
static int cases = 0, wrong = 0;

/* How a process ended, and the last line it wrote. */
enum End { ENDS, STOPS, RACES };
template <class Run>
static void one(const std::string& name, End want, const Run& run) {
  ++cases;
  fflush(nullptr);
  int ends[2];
  if (pipe(ends)) exit(2);
  const pid_t child = fork();
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0);
    const rlimit limit = {10, 10};
    setrlimit(RLIMIT_CPU, &limit);  // ten seconds of a processor, so that a busy machine is no hang
    alarm(100);                     // and one that waits without a processor
    dup2(ends[1], 2);
    close(ends[0]), close(ends[1]);
    _exit(run() ? 0 : 1);
  }
  close(ends[1]);
  std::string text;
  char part[512];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) text.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  waitpid(child, &status, 0);
  while (!text.empty() && text.back() == '\n') text.pop_back();
  const bool stopped = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, race = text.find("a data race") != text.npos;
  const bool right = want == ENDS ? WIFEXITED(status) && !WEXITSTATUS(status) && text.empty() : stopped && race == (want == RACES);
  if (right) return;
  ++wrong;
  const char* const names[] = {"a run to its end", "a stop", "a race"};
  printf("WRONG %s: want %s, got %s%s%s\n", name.c_str(), names[want], stopped ? race ? "a race" : "a stop" : WIFSIGNALED(status) ? "no end" : WEXITSTATUS(status) ? "other words" : "a run to its end",
         text.empty() ? "" : ": ", text.substr(0, 150).c_str());
}
#define INVALID(name, ...) one(name, STOPS, [] { LAUNCH(1, __VA_ARGS__); return true; })

int main() {
#define VALID(kernel)                                                                                                         \
  one(#kernel, ENDS, [] {                                                                                                     \
    LAUNCH(kBlocks, kernel(out));                                                                                             \
    for (uint32_t i = 0; i < kBlocks * kThreads; ++i) if (out[i] != golden::kernel[i]) return false;                          \
    return true;                                                                                                              \
  });
  KERNELS(VALID)
#define REFUSE(kernel) INVALID(#kernel, kernel(out));
  REFUSED(REFUSE)

  INVALID("barrier 16", __barrier_sync(16));
  INVALID("barrier -1", __barrier_sync(~0u));
  INVALID("barrier 16 with a count", __barrier_sync_count(16, 128));
  INVALID("a count of 33", __barrier_sync_count(1, 33));
  INVALID("a count of half a warp", if (WARP == 0) __barrier_sync_count(1, 16));
  INVALID("a count of 0", __barrier_sync_count(1, 0));
  INVALID("a count above the block's", __barrier_sync_count(1, 160));
  INVALID("two warps at a count of three", if (WARP < 2) __barrier_sync_count(1, 96));
  INVALID("three warps at a count of two", if (WARP < 3) __barrier_sync_count(1, 64));
  INVALID("counts of 64 and 96 at one barrier", if (WARP < 3) __barrier_sync_count(1, WARP ? 96 : 64));
  INVALID("the lanes of a warp at two barriers", __barrier_sync(LANE == 7));
  INVALID("the lanes of a warp with two counts", if (WARP < 2) __barrier_sync_count(1, LANE == 7 ? 32 : 64));
  INVALID("warps at two barriers, each for all", __barrier_sync(WARP == 1));
  INVALID("a count of all when a warp has ended", if (WARP) __barrier_sync_count(1, 128));
  INVALID("a pair that waits for one at the barrier of all", if (WARP == 0) __barrier_sync_count(1, 64); __barrier_sync(0));
  INVALID("a round too many", for (uint32_t r = 0; r < (WARP == 3 ? 5 : 4); ++r) __barrier_sync_count(2, 128));
  one("a barrier outside a kernel", STOPS, [] {
#ifdef REFERENCE
    reference::stop("not a case of the reference");
#else
    __barrier_sync(1);
#endif
    return true;
  });
#if !defined(REFERENCE) && !defined(AS_SYNCTHREADS)
  // What the scheduler has to see to. A warp looks for a word that comes only behind a barrier where others meet.
#define AWAIT(cell) while (!__atomic_load_n(&global[cell], __ATOMIC_RELAXED)) emu::look_again()
#define SET(cell) __atomic_fetch_add(&global[cell], 1u, __ATOMIC_RELAXED)
#define GOES(name, ...) one(name, ENDS, [] { LAUNCH(1, __VA_ARGS__); return true; })
  GOES("a warp looks for what a pair does behind its barrier", if (WARP == 3) AWAIT(0); if (WARP < 2) { __barrier_sync_count(1, 64); SET(0); });
  GOES("warps look for what one does behind its __syncthreads(), which is their barrier 0", if (WARP == 1) { __syncthreads(); SET(0); } else { __barrier_sync(0); AWAIT(0); } __barrier_sync(2));
  GOES("a warp ends while others look", if (WARP == 2) return; if (WARP == 3) { __barrier_sync_count(4, 32); AWAIT(1); } else __barrier_sync_count(5, 64); if (WARP < 2) { __barrier_sync_count(6, 64); SET(1); } __barrier_sync(7));
  GOES("the last one to come has ended", for (uint32_t r = 0; r < 2u + WARP; ++r) __barrier_sync(11));
  GOES("the barrier of the cluster behind one with a number", __barrier_sync_count(8 + WARP / 2, 64); __cluster_barrier_arrive(); __cluster_barrier_wait(); __barrier_sync(8); __syncthreads());
  GOES("a warp at the barrier of the cluster, and others at one with a number", if (WARP < 2) { __barrier_sync_count(1, 64); } __cluster_barrier_arrive(); if (WARP > 1) { __barrier_sync_count(1, 64); } __cluster_barrier_wait());
  INVALID("the barrier of the cluster waits for a warp at one with a number", if (WARP) { __cluster_barrier_arrive(); __cluster_barrier_wait(); } else __barrier_sync_count(3, 64));
  INVALID("some at __syncthreads(), others at barrier 1", if (WARP % 2) __syncthreads(); else __barrier_sync(1));
  INVALID("a lane at a barrier, the others at a shuffle", if (LANE == 3) __barrier_sync(1); else __shfl_xor_sync(0xFFFFFFFFu, 1u, 1));
#endif
#ifdef CUDA_EMU_SHARED_RACES
  // What a barrier orders: those who met at it, and nobody else.
#define RACE(name, end, ...) one(name, end, [] { emu::register_global_memory(global, sizeof global); LAUNCH(2, __VA_ARGS__); return true; })
  RACE("written by one of a pair, read by the other", ENDS, if (!threadIdx.x) smem[9] = 1; if (WARP < 2) __barrier_sync_count(1, 64); if (threadIdx.x == 40) sink = smem[9]);
  RACE("written in one pair, read in the other", RACES, if (!threadIdx.x) smem[9] = 1; __barrier_sync_count(1 + WARP / 2, 64); if (threadIdx.x == 70) sink = smem[9]);
  RACE("the same behind a barrier of all", ENDS, if (!threadIdx.x) smem[9] = 1; __barrier_sync_count(1 + WARP / 2, 64); __barrier_sync(3); if (threadIdx.x == 70) sink = smem[9]);
  RACE("handed on by a warp that meets both", ENDS, if (!threadIdx.x) smem[9] = 1; if (WARP < 2) __barrier_sync_count(1, 64); if (WARP == 1 || WARP == 2) __barrier_sync_count(2, 64); if (threadIdx.x == 70) sink = smem[9]);
  RACE("handed on in the wrong order", RACES, if (!threadIdx.x) smem[9] = 1; if (WARP == 1 || WARP == 2) __barrier_sync_count(2, 64); if (WARP < 2) __barrier_sync_count(1, 64); if (threadIdx.x == 70) sink = smem[9]);
  RACE("written behind the barrier", RACES, __barrier_sync(4); if (!threadIdx.x) smem[9] = 1; if (threadIdx.x == 40) sink = smem[9]);
  RACE("one warp alone", RACES, if (!threadIdx.x) smem[9] = 1; if (WARP == 0) __barrier_sync_count(1, 32); if (threadIdx.x == 40) sink = smem[9]);
  RACE("the lanes of one warp alone", ENDS, if (!threadIdx.x) smem[9] = 1; if (WARP == 0) __barrier_sync_count(1, 32); if (threadIdx.x == 5) sink = smem[9]);
  RACE("written by a lane that ends, and not before a barrier", RACES, __barrier_sync(4); if (!threadIdx.x) { smem[9] = 1; return; } __barrier_sync(4); if (threadIdx.x == 40) sink = smem[9]);
  RACE("written before a barrier by a lane that then ends", ENDS, if (!threadIdx.x) smem[9] = 1; __barrier_sync(4); if (!threadIdx.x) return; __barrier_sync(4); if (threadIdx.x == 40) sink = smem[9]);
  RACE("no order of two blocks", RACES, if (!threadIdx.x && !blockIdx.x) global[0] = 1; __barrier_sync(4); if (threadIdx.x == 40 && blockIdx.x) sink = global[0]);
#endif
  printf("%d cases, %d not as declared\n", cases, wrong);
  return wrong != 0;
}
