// SPDX-License-Identifier: Apache-2.0
// __syncthreads_count and __syncthreads_and as an order of memory, beside __syncthreads_or and __syncthreads, with the race check. Kernels whose accesses a
// block barrier orders run, and leave the words that follow from the tags. Kernels that lack it stop, and the message names the first two accesses.
//
// One thread writes and one of another warp reads, so in the two fixed warp orders the race that is found first does not depend on the order of lanes.
// Linked without the race check all of them run to their end. Synthetic CPU test of the emulator's own contract: no claim about a device.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>

#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#define CUDA_EMU_ENABLE_SYNCTHREADS_COUNT
#define CUDA_EMU_ENABLE_SYNCTHREADS_AND
#include "api.h"
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

namespace {
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
void check_global(const volatile void* base, size_t bytes) { emu::register_global_memory((const void*)base, bytes); }
uint64_t shared_accesses() { return emu::shared_accesses_checked(); }
uint64_t global_accesses() { return emu::global_accesses_checked(); }
#else
constexpr bool kChecked = false;
void check_global(const volatile void*, size_t) {}
uint64_t shared_accesses() { return 0; }
uint64_t global_accesses() { return 0; }
#endif

constexpr uint32_t kWidth = 96, kBlocks = 2, kRounds = 4, kShared = kWidth * 4, kSeconds = 20;
alignas(128) uint8_t region[kShared + 4096];
volatile uint32_t* const s = (volatile uint32_t*)region;  // volatile: each access in the source is one access of four bytes at every level
alignas(128) volatile uint32_t g[kBlocks * kWidth];
#define T threadIdx.x

/* ---- the barrier ----------------------------------------------------------------------------------------------------------------------- */

enum Kind { kPlain, kOr, kCount, kAnd, kInTurn };
const char* const kKinds[] = {"__syncthreads", "__syncthreads_or", "__syncthreads_count", "__syncthreads_and", "all four in turn"};
Kind kind;
int meet(Kind k, int predicate) {
  switch (k) {
    case kOr: return __syncthreads_or(predicate);
    case kCount: return __syncthreads_count(predicate);
    case kAnd: return __syncthreads_and(predicate);
    default: __syncthreads(); return 0;
  }
}
void nobody() { (void)meet(kind, 0); }  // no thread votes yes, and it is a barrier all the same

/* ---- all threads: each writes, and reads what two other warps wrote ---------------------------------------------------------------------- */

uint32_t tag(uint32_t space, uint32_t b, uint32_t r, uint32_t t) { return 0x10000000 * (space + 1) | b << 20 | r << 12 | t; }
int predicate(uint32_t r, uint32_t t) {
  switch (r) {
    case 1: return t % 2 ? -3 : 0;
    case 2: return 5;
    case 3: return t == kWidth - 1 ? 256 : 0;
    default: return 0;
  }
}
uint32_t result(Kind k, uint32_t r) {
  constexpr uint32_t kYes[kRounds] = {0, kWidth / 2, kWidth, 1};
  return k == kCount ? kYes[r] : k == kOr ? uint32_t(r != 0) : k == kAnd ? uint32_t(r == 2) : 0u;
}
Kind in_round(uint32_t barrier) { return kind == kInTurn ? Kind(barrier % 4) : kind; }
uint32_t seen[kBlocks][kRounds][kWidth][6];
void rounds() {
  const uint32_t b = blockIdx.x, t = T, one = (t + 32) % kWidth, two = (t + 64) % kWidth;
  for (uint32_t r = 0; r < kRounds; ++r) {  // the same places again: a generation of its own for each of the eight barriers
    uint32_t* const out = seen[b][r][t];
    s[t] = tag(0, b, r, t);
    g[b * kWidth + t] = tag(1, b, r, t);
    out[0] = uint32_t(meet(in_round(2 * r), predicate(r, t)));
    out[1] = s[one];
    out[2] = s[two];
    out[3] = g[b * kWidth + one];
    out[4] = g[b * kWidth + two];
    out[5] = uint32_t(meet(in_round(2 * r + 1), 0));  // the next writes come behind these reads
  }
}

/* ---- one thread that writes and one that reads --------------------------------------------------------------------------------------------- */

constexpr uint32_t kWriter = 3, kReader = 37, kBefore = 70, kWord = 21, kOther = 5;  // the threads are of three warps
bool in_global;
volatile uint32_t* cell(uint32_t word) { return in_global ? g + word : s + word; }
uint32_t read_back[3];
volatile uint32_t sink;

void both() {
  if (T == kWriter) *cell(kWord) = 1;
  if (T == kReader) sink = *cell(kWord);
}
void in_order(uint32_t word) {
  for (uint32_t i = 0; i < 3; ++i) {
    if (T == kWriter) *cell(word) = tag(in_global, blockIdx.x, i, 77);
    nobody();
    if (T == kReader) read_back[i] = *cell(word);
    nobody();
  }
}
void ordered() { in_order(kWord); }
void before_the_barrier() {
  both();
  nobody();
}
void in_the_predicate() {
  if (T == kWriter) *cell(kWord) = 1;
  if (kind == kOr) (void)__syncthreads_or(T == kReader && *cell(kWord));
  if (kind == kCount) (void)__syncthreads_count(T == kReader && *cell(kWord));
  if (kind == kAnd) (void)__syncthreads_and(T == kReader && *cell(kWord));
}
void behind_the_barrier() {
  if (T == kBefore) *cell(kWord) = 1;  // ordered with both of the others, so no message names it
  nobody();
  both();
  nobody();
}
void only_the_warp() {
  nobody();
  if (T == kWriter) *cell(kWord) = 1;
  __syncwarp();
  __syncwarp();
  if (T == kReader) sink = *cell(kWord);
  nobody();
}
void in_the_next_block() {
  if (blockIdx.x == 0) in_order(kOther);
  else before_the_barrier();
}
void busy() { in_order(kOther); }
void between_blocks() {
  nobody();
  if (blockIdx.x == 0 && T == kWriter) *cell(kWord) = 1;
  nobody();
  if (blockIdx.x == 1 && T == kReader) sink = *cell(kWord);
  nobody();
}
void writes_last() {
  nobody();
  if (T == kWriter) g[kWord] = tag(1, 0, 0, 78), s[kWord] = 1;
}
void reads_first() {
  if (T == kReader) {
    read_back[0] = g[kWord];
    s[kWord] = 7;
    read_back[1] = s[kWord];
  }
  nobody();
}

/* ---- what the host finds ----------------------------------------------------------------------------------------------------------------------- */

void run(uint32_t blocks, void (*kernel)()) { emu::run_grid(blocks, kWidth, kShared, kernel); }
struct Tally {
  uint32_t words = 0, unlike = 0;
  void same(uint64_t is, uint64_t want) { words++, unlike += is != want; }
  void accesses(uint64_t shared, uint64_t global) {
    if (kChecked) same(shared_accesses(), shared), same(global_accesses(), global);
  }
  void say() const { fprintf(stderr, "%u words, %u unlike\n", words, unlike); }
};
std::string words(uint32_t n, uint32_t counts) { return std::to_string(n + (kChecked ? counts : 0)) + " words, 0 unlike\n"; }

void judge_rounds() {
  run(kBlocks, rounds);
  Tally tally;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t r = 0; r < kRounds; ++r)
      for (uint32_t t = 0; t < kWidth; ++t) {
        const uint32_t *is = seen[b][r][t], one = (t + 32) % kWidth, two = (t + 64) % kWidth;
        tally.same(is[0], result(in_round(2 * r), r));
        tally.same(is[1], tag(0, b, r, one));
        tally.same(is[2], tag(0, b, r, two));
        tally.same(is[3], tag(1, b, r, one));
        tally.same(is[4], tag(1, b, r, two));
        tally.same(is[5], 0);
      }
  tally.accesses(2304, 2304);
  tally.say();
}
void judge_ordered() {
  run(1, ordered);
  Tally tally;
  for (uint32_t i = 0; i < 3; ++i) tally.same(read_back[i], tag(in_global, 0, i, 77));
  tally.accesses(in_global ? 0 : 6, in_global ? 6 : 0);
  tally.say();
}
// The end of a launch orders everything, and the next one starts with no access of it.
void judge_launches() {
  Tally tally;
  run(1, writes_last);
  tally.accesses(1, 1);
  run(1, reads_first);
  tally.accesses(2, 1);
  tally.same(read_back[0], tag(1, 0, 0, 78));
  tally.same(read_back[1], 7);
  tally.say();
}

/* ---- one process for each ------------------------------------------------------------------------------------------------------------------------ */

uint32_t cases = 0, wrong = 0;
// "read (code 0x12ab)" is "read": the place depends on the build.
std::string without_code(std::string said) {
  for (size_t at; (at = said.find(" (code 0x")) != std::string::npos;) said.erase(at, said.find(')', at) + 1 - at);
  return said;
}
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
    emu::shared_region(region, sizeof region);
    check_global(g, sizeof g);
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
  said = without_code(said);
  cases++;
  if (said == want && end == want_end) return;
  wrong++;
  fprintf(stderr, "%s, %s, %s: ends with %d, not %d\n got  %s\n want %s\n", kKinds[kind], name.c_str(), order, end, want_end, said.c_str(), want.c_str());
}

struct Fault {
  const char* name;
  void (*kernel)();
  uint32_t blocks, now_block, other_block;  // and the blocks that the message names
};
const Fault kFaults[] = {
    {"both before the barrier", before_the_barrier, 1, 0, 0},
    {"the read in the predicate", in_the_predicate, 1, 0, 0},
    {"both behind the barrier", behind_the_barrier, 1, 0, 0},
    {"only a warp barrier between", only_the_warp, 1, 0, 0},
    {"in the block behind one with barriers", in_the_next_block, 2, 1, 1},
    {"in the launch behind one with barriers", before_the_barrier, 1, 0, 0},
    {"in two blocks", between_blocks, 2, 1, 0},
};
// Of the two accesses the one that ran later is told first, and stops.
std::string race(const Fault& f, bool descending) {
  const bool reads = f.kernel == between_blocks || !descending;  // the later one: the first block ends before the second one starts, in any order of warps
  const uint32_t now = reads ? kReader : kWriter, other = reads ? kWriter : kReader;
  return std::string("cuda_emu: a data race in ") + (in_global ? "global" : "shared") + " memory at byte " + std::to_string(4 * kWord) + ": no barrier orders this " +
         (reads ? "read and the write" : "write and the read") + " by thread " + std::to_string(other) + " (block " + std::to_string(f.other_block) + ".0.0)" +
         (in_global ? "; global registration 0" : "") + " (block " + std::to_string(f.now_block) + ".0.0, thread " + std::to_string(now) + ", warp " +
         std::to_string(now / 32) + ", lane " + std::to_string(now % 32) + ")\n";
}
}  // namespace

int main() {
  emu::require_build();
  const char* const kOrders[] = {"ascending", "descending", "interleaved:17"};
  for (const Kind k : {kPlain, kOr, kCount, kAnd, kInTurn}) {
    kind = k;
    for (const char* order : kOrders) expect("tags of all threads", order, judge_rounds, words(4608, 2), 0);
    if (k == kInTurn) break;
    for (const char* order : kOrders) {
      for (const bool global : {false, true}) {
        in_global = global;
        expect(global ? "ordered, global" : "ordered, shared", order, judge_ordered, words(3, 2), 0);
      }
      expect("two launches", order, judge_launches, words(2, 4), 0);
    }
    for (const Fault& f : kFaults)
      for (const bool global : {false, true})
        for (const bool descending : {false, true}) {
          if (f.kernel == in_the_predicate && k == kPlain) continue;  // it has none
          if (f.kernel == between_blocks && !global) continue;        // each block has shared memory of its own
          in_global = global;
          const bool second_launch = &f == &kFaults[5];
          expect(std::string(f.name) + (global ? ", global" : ", shared"), kOrders[descending],
                 [&f, second_launch] {
                   if (second_launch) run(1, busy);
                   run(f.blocks, f.kernel);
                   fputs("the launch came back\n", stderr);
                   _exit(3);
                 },
                 kChecked ? race(f, descending) : "the launch came back\n", kChecked ? -SIGABRT : 3);
        }
  }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
