// SPDX-License-Identifier: Apache-2.0
// What must stop, and what is then done of the launch. stops CASE prints two counts from memory that outlives the abort: the threads that wrote before the barrier, and behind it.
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

alignas(128) static thread_local unsigned char region[8192];
struct Done { volatile uint32_t before, behind; };
static Done* done;

static void early() { ++done->before; }
static void late() { ++done->behind; }
static void ready() { emu::shared_region(region, sizeof region); }

int main(int argc, char** argv) {
  const char* const which = argc > 1 ? argv[1] : "";
  done = static_cast<Done*>(mmap(nullptr, sizeof(Done), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  const pid_t child = fork();
  if (!child) {
    // check.py keeps the crash reporter of the host out
    ready();
    int known = 0;
#define CASE(NAME, TOGETHER, RUN, ...)                                                    \
  if (!strcmp(which, NAME)) {                                                             \
    known = 1;                                                                            \
    emu::blocks_together(TOGETHER, ready, 20000);                                         \
    RUN([] __VA_ARGS__);                                                                  \
  }
#define ORDINARY(...) emu::run_grid(2, 64, 64, __VA_ARGS__)
#define COOPERATIVE(...) emu::run_cooperative_grid(2, 64, 64, __VA_ARGS__)
#define THREE(...) emu::run_cooperative_grid(3, 64, 64, __VA_ARGS__)
#define AFTERWARDS(...) emu::run_cooperative_grid(2, 64, 64, [] { emu::grid_sync(); }), emu::run_grid(2, 64, 64, __VA_ARGS__)
#define HOST(...) (__VA_ARGS__)()
    CASE("ordinary", 1, ORDINARY, { emu::grid_sync(); late(); })
    CASE("ordinary side by side", 2, ORDINARY, { emu::grid_sync(); late(); })
    CASE("ordinary arrival", 2, ORDINARY, { emu::grid_arrive(); late(); })
    CASE("ordinary wait", 2, ORDINARY, { emu::grid_wait(1); late(); })
    CASE("ordinary with work", 1, ORDINARY, { early(); emu::grid_sync(); late(); })
    CASE("ordinary after a cooperative one", 2, AFTERWARDS, { emu::grid_sync(); late(); })
    CASE("too few side by side", 2, THREE, { early(); emu::grid_sync(); late(); })
    CASE("none side by side", 1, COOPERATIVE, { early(); emu::grid_sync(); late(); })
    CASE("a block leaves", 2, COOPERATIVE, { if (blockIdx.x) return; early(); emu::grid_sync(); late(); })
    CASE("a block meets once less", 2, COOPERATIVE, { early(); emu::grid_sync(); if (blockIdx.x) return; emu::grid_sync(); late(); })
    CASE("thread 0 leaves", 2, COOPERATIVE, { if (!threadIdx.x) return; early(); emu::grid_sync(); late(); })
    CASE("thread 0 leaves between the parts", 2, COOPERATIVE, { early(); const uint64_t mine = emu::grid_arrive(); if (!threadIdx.x) return; emu::grid_wait(mine); late(); })
    CASE("a second arrival", 2, COOPERATIVE, { early(); emu::grid_arrive(); emu::grid_arrive(); late(); })
    CASE("a wait alone", 2, COOPERATIVE, { early(); emu::grid_wait(1); late(); })
    CASE("an old arrival", 2, COOPERATIVE, { early(); const uint64_t old = emu::grid_arrive(); emu::grid_wait(old); emu::grid_arrive(); emu::grid_wait(old); late(); })
    CASE("on the host", 1, HOST, { emu::grid_sync(); late(); })
    CASE("control", 2, COOPERATIVE, { early(); emu::grid_sync(); if (threadIdx.x == 63) return; emu::grid_wait(emu::grid_arrive()); late(); })
    CASE("arrives and leaves", 2, COOPERATIVE, { early(); const uint64_t mine = emu::grid_arrive(); if (blockIdx.x) return; emu::grid_wait(mine); late(); })
#ifdef CUDA_EMU_SHARED_RACES
    static uint32_t words[128];
#define RACE(NAME, ...)                                                                   \
  if (!strcmp(which, NAME)) known = 1, emu::register_global_memory(words, sizeof words), emu::blocks_together(2, ready, 20000), COOPERATIVE([] __VA_ARGS__);
#define ME (blockIdx.x * 64 + threadIdx.x)
#define OTHER ((1 - blockIdx.x) * 64 + (threadIdx.x + 9) % 64)
    static volatile uint32_t sink;
    RACE("race: no barrier", { words[ME] = 1; __syncthreads(); sink = words[OTHER]; })
    RACE("race: read before the wait", { words[ME] = 1; const uint64_t a = emu::grid_arrive(); sink = words[OTHER]; emu::grid_wait(a); })
    RACE("race: write behind the arrival", { const uint64_t a = emu::grid_arrive(); words[ME] = 1; emu::grid_wait(a); sink = words[OTHER]; })
    RACE("race: none", { words[ME] = 1; const uint64_t a = emu::grid_arrive(); sink = words[ME]; emu::grid_wait(a); sink = words[OTHER]; emu::grid_sync(); words[ME] = 2; emu::grid_sync(); sink = words[OTHER]; })
#endif
    _exit(!known ? 9 : emu::cooperative() ? 8 : 0);  // on the host no launch is running
  }
  int status = 0;
  waitpid(child, &status, 0);
  printf("%d %u %u\n", WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status), done->before, done->behind);
  return 0;
}
