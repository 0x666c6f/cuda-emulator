// SPDX-License-Identifier: Apache-2.0
// A launch inside another one of the same host thread, by emu::run_grid and by cudaLaunchKernelEx. The two would share the lanes, the scheduler and the
// shared memory, so the inner one must be refused before it changes anything, and before its own arguments are looked at. It is tried from a lane, from the
// callback of a warp instruction, and from the destructor of what the body of the launch before has captured, where the scheduler has no current lane. B.cur
// alone would let the last one pass.
//
// At the SIGABRT of the stop the state of the outer launch that can be seen is compared, and that the inner kernel has not run. Two stand-ins, functions of this file,
// show that a change and an inner kernel would be noticed.
//
// Legal launches stay: one behind the other, on two host threads at once, and from a lane on another host thread, which has a scheduler of its own.
//
// Only for a tree where the launch is refused. Without that these calls have no defined end. source.py tells it from the text, and CTest runs this only
// behind it. Synthetic CPU test: no device or timing claim. Every run is a process of its own, and its whole output and its exit code or signal are compared.
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>

#include "api.h"
#include "cuda_builtins.h"
#include "launch_ex.h"

namespace {
constexpr uint32_t kSeconds = 20, kShared = 128, kLane = 37;  // kLane: lane 5 of the second warp, in the second block
alignas(128) uint8_t region[kShared + 4096];
#define T threadIdx.x
uint32_t word(uint32_t launch, uint32_t block, uint32_t t) { return 0x10000 * launch + 0x100 * block + t + 1; }

/* ---- the inner launch ------------------------------------------------------------------------------------------------------------ */

// The arguments of kBadBlock, kNoConfig and kBadGrid are refused on the host with messages of their own. Here the place of the launch comes first.
enum Entry { kDirect, kBadBlock, kConfig, kNoConfig, kBadGrid, kEntries, kChanges = kEntries, kRunsInner };
const char* const kEntryNames[] = {"run_grid", "run_grid of half a warp", "cudaLaunchKernelEx", "cudaLaunchKernelEx without a configuration",
                                   "cudaLaunchKernelEx of an empty grid", "a stand-in that changes the outer launch", "a stand-in that runs the inner kernel"};
Entry entry;
uint32_t inner_ran = 0;
void inner() { inner_ran++; }
void launch() {
  const cudaLaunchConfig_t good = {1, 32, 0, nullptr, nullptr, 0}, empty = {dim3(0), 32, 0, nullptr, nullptr, 0}, *const none = nullptr;
  switch (entry) {
    case kDirect: emu::run_grid(1, 32, 0, inner); return;
    case kBadBlock: emu::run_grid(1, 16, 0, inner); return;
    case kConfig: cudaLaunchKernelEx(&good, inner); return;
    case kNoConfig: cudaLaunchKernelEx(none, inner); return;
    case kBadGrid: cudaLaunchKernelEx(&empty, inner); return;
    case kChanges:
      emu::B.idx = {9, 9, 9};
      region[0] ^= 1;
      emu::stop("a stand-in");
    case kRunsInner:
      inner();
      emu::stop("a stand-in");
  }
}

/* ---- the outer launch, as it is before the inner one ------------------------------------------------------------------------------- */

uint32_t got[2][64];
struct Saved {
  emu::Fiber* lane;
  jmp_buf at, scheduler;
  emu::State state;
  emu::WarpFn fn;
  emu::Lane own;
  const void* barrier;
  uint32_t tid;
  uint3 idx;
  dim3 grid, dims;
  uint64_t rng, launches;
  uint8_t* sm;
  size_t capacity, size;
  uint8_t bytes[sizeof region];
} saved;
bool alike(dim3 a, dim3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
void save() {
  emu::Block& b = emu::B;
  emu::Fiber* const f = saved.lane = b.cur;
  memcpy(&saved.scheduler, &b.scheduler, sizeof(jmp_buf));
  saved.idx = b.idx, saved.grid = b.grid, saved.dims = b.dims, saved.rng = b.rng, saved.launches = emu::launch_count();
  saved.sm = b.sm, saved.capacity = b.sm_cap, saved.size = b.sm_size;
  memcpy(saved.bytes, region, sizeof region);
  if (!f) return;
  memcpy(&saved.at, &f->at, sizeof(jmp_buf));
  saved.state = f->state, saved.fn = f->fn, saved.own = f->lane, saved.barrier = f->barrier, saved.tid = f->tid.x;
}
void report(int) {
  const emu::Block& b = emu::B;
  const emu::Fiber* const f = b.cur;
  uint32_t things = 0, bytes = 0, unlike = 0;
  things += f != saved.lane;
  things += memcmp(&saved.scheduler, &b.scheduler, sizeof(jmp_buf)) != 0;
  things += saved.idx.x != b.idx.x || saved.idx.y != b.idx.y || saved.idx.z != b.idx.z;
  things += !alike(saved.grid, b.grid);
  things += !alike(saved.dims, b.dims);
  things += saved.rng != b.rng;
  things += saved.launches != emu::launch_count();
  things += !emu::launching();
  things += saved.sm != b.sm || saved.capacity != b.sm_cap || saved.size != b.sm_size;
  if (f && f == saved.lane) {
    things += memcmp(&saved.at, &f->at, sizeof(jmp_buf)) != 0;
    things += saved.state != f->state;
    things += saved.fn != f->fn;
    things += memcmp(&saved.own, &f->lane, sizeof f->lane) != 0;
    things += saved.barrier != f->barrier;
    things += saved.tid != f->tid.x;
  }
  for (size_t i = 0; i < sizeof region; i++) bytes += saved.bytes[i] != region[i];
  for (uint32_t t = 0; t < 64; t++) unlike += got[0][t] != word(0, 0, t);  // the first block, or the launch before
  fprintf(stderr, "%u things and %u shared bytes changed, the inner kernel ran %u times, 64 words, %u unlike\n", things, bytes, inner_ran, unlike);
}
bool armed = false;
void hook() {
  if (!armed) return;
  save();
  launch();
  fputs("the inner launch came back\n", stderr);
  _exit(3);  // not exit: a lane may run
}

enum Where { kFromLane, kCallback, kDestructor };
const char* const kWhereNames[] = {"a lane", "a warp callback", "a destructor of the launch before"};
Where where;
void outer() {
  const uint32_t t = T;
  got[blockIdx.x][t] = word(0, blockIdx.x, t);
  region[t] = uint8_t(3 * t + blockIdx.x);
  if (blockIdx.x == 0) return;
  if (where == kFromLane && t == kLane) hook();
  if (where == kCallback && t >= 32) emu::warp_op([](emu::Lane* const*) { hook(); }, nullptr, 0);
}
void launch_inside() {
  if (where == kDestructor) {
    static int ended;
    const std::shared_ptr<void> end(&ended, [](void*) { hook(); });
    emu::run_grid(1, 64, kShared, [end] { got[0][T] = word(0, 0, T); });
  }
  // From here on only the emulator has that body. It lets go of it when the next launch brings its own, with the new geometry in place.
  armed = true;
  emu::run_grid(2, 64, kShared, outer);
}

/* ---- legal launches ------------------------------------------------------------------------------------------------------------------ */

struct Tally {
  uint32_t words = 0, unlike = 0;
  void same(uint64_t is, uint64_t want) { words++, unlike += is != want; }
};
void say(const Tally& t) { fprintf(stderr, "%u words, %u unlike\n", t.words, t.unlike); }

uint32_t now;  // the launch
uint32_t out[3][3][64];
uint64_t counts[3];  // as a lane reads them
void one_of_three() {
  out[now][blockIdx.x][T] = word(now, blockIdx.x, T);
  if (T == 0) counts[now] = emu::launch_count();
}
void one_behind_the_other() {
  static const uint32_t kBlocks[] = {2, 1, 3}, kThreads[] = {64, 32, 32};
  Tally t;
  for (now = 0; now < 3; now++) {
    const cudaLaunchConfig_t c = {kBlocks[now], kThreads[now], kShared, nullptr, nullptr, 0};
    if (now == 1) cudaLaunchKernelEx(&c, one_of_three);
    else emu::run_grid(kBlocks[now], kThreads[now], kShared, one_of_three);
    t.same(emu::launching(), false);
    t.same(counts[now], now + 1);
    for (uint32_t block = 0; block < kBlocks[now]; block++)
      for (uint32_t i = 0; i < kThreads[now]; i++) t.same(out[now][block][i], word(now, block, i));
  }
  t.same(emu::launch_count(), 3);
  say(t);
}

// Two host threads, each with a launch, and both are in it at once. A lane of each starts a third and a fourth host thread, waits for it, and goes on.
alignas(128) thread_local uint8_t own_region[kShared + 4096];
std::atomic<uint32_t> inside{0};
struct Result {
  uint32_t outer[2][64], other[32];
  uint64_t outer_launches, other_launches;
} results[2];
void on_a_host_thread(uint32_t id) {
  Result& r = results[id];
  emu::shared_region(own_region, sizeof own_region);
  emu::run_grid(2, 64, kShared, [&r, id] {
    const uint32_t t = T, block = blockIdx.x;
    if (block == 0 && t == 0) {
      inside++;
      while (inside < 2) sched_yield();  // the alarm ends it if the other one never comes
    }
    if (block == 1 && t == kLane)
      std::thread([&r, id] {
        emu::shared_region(own_region, sizeof own_region);
        emu::run_grid(1, 32, kShared, [&r, id] { r.other[T] = word(id + 2, 0, T); });
        r.other_launches = emu::launch_count();
      }).join();
    r.outer[block][t] = word(id, block, t);
  });
  r.outer_launches = emu::launch_count();
}
void at_once() {
  std::thread first(on_a_host_thread, 0), second(on_a_host_thread, 1);
  first.join();
  second.join();
  Tally t;
  for (uint32_t id = 0; id < 2; id++) {
    const Result& r = results[id];
    for (uint32_t i = 0; i < 128; i++) t.same(r.outer[i / 64][i % 64], word(id, i / 64, i % 64));
    for (uint32_t i = 0; i < 32; i++) t.same(r.other[i], word(id + 2, 0, i));
    t.same(r.outer_launches, 1);
    t.same(r.other_launches, 1);
  }
  t.same(emu::launch_count(), 0);
  say(t);
}

/* ---- one process for each -------------------------------------------------------------------------------------------------------------- */

uint32_t cases = 0, wrong = 0;
// An end is an exit code, or a signal as a negative number.
void expect(const std::string& name, const char* order, const std::function<void()>& body, const std::string& want, int want_end) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends)) abort();
  const pid_t pid = fork();
  if (pid < 0) abort();
  if (pid == 0) {
    dup2(ends[1], STDERR_FILENO);
    close(ends[0]);
    close(ends[1]);
    prctl(PR_SET_PDEATHSIG, SIGKILL);  // it does not outlive a test that CTest ends
    prctl(PR_SET_DUMPABLE, 0);         // no crash report for an expected stop
    alarm(kSeconds);                   // no case expects a SIGALRM
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    unsetenv("CUDA_EMU_BLOCK_ORDER");
    signal(SIGABRT, report);
    body();
    _exit(0);
  }
  close(ends[1]);
  std::string said;
  char part[512];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) abort();
  const int end = WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
  cases++;
  if (said == want && end == want_end) return;
  wrong++;
  fprintf(stderr, "%s, %s: ends with %d, not %d\n got  %s\n want %s\n", name.c_str(), order, end, want_end, said.c_str(), want.c_str());
}
void judge(Where from, Entry what) {
  where = from;
  entry = what;
  // The message has the current lane, and thread 0 where there is none. The next launch has set its block when the destructor runs.
  static const uint32_t kThread[] = {kLane, 63, 0};
  const uint32_t t = kThread[from];
  const std::string block = what == kChanges ? "9.9.9" : from == kDestructor ? "0.0.0" : "1.0.0";
  const char* const text = what >= kEntries ? "a stand-in" : "a launch from inside a kernel";
  const std::string changed = what == kChanges ? "1 things and 1 shared bytes" : "0 things and 0 shared bytes";
  expect(std::string(kEntryNames[what]) + " from " + kWhereNames[from], "ascending", launch_inside,
         std::string("cuda_emu: ") + text + " (block " + block + ", thread " + std::to_string(t) + ", warp " + std::to_string(t / 32) + ", lane " +
             std::to_string(t % 32) + ")\n" + changed + " changed, the inner kernel ran " + (what == kRunsInner ? "1" : "0") + " times, 64 words, 0 unlike\n",
         -SIGABRT);
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:7"}) {
    expect("one behind the other", order, one_behind_the_other, "263 words, 0 unlike\n", 0);
    expect("at once", order, at_once, "325 words, 0 unlike\n", 0);
  }
  for (const Where from : {kFromLane, kCallback, kDestructor})
    for (int what = 0; what < kEntries; what++) judge(from, Entry(what));
  judge(kFromLane, kChanges);
  judge(kFromLane, kRunsInner);
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
