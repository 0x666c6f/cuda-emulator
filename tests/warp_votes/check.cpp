// SPDX-License-Identifier: Apache-2.0
// __any_sync and __all_sync: the answers of independent warps, the calls that must stop, and that a vote is no fence. Every run is a process of its own,
// and its whole output and its exit code or signal are compared.
//
// The last kernels are the same in every build. Without the race check they run, and even read what a device need not give them. With it the two
// that have only a vote between the accesses stop. Synthetic CPU test: no claim about a device's order or time.
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>

#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_ALL_SYNC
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
constexpr uint32_t kAll = 0xFFFFFFFF, kShared = 128, kSeconds = 20;
alignas(128) uint8_t region[kShared + 4096];
#define T threadIdx.x

struct Tally {
  uint32_t words = 0, unlike = 0;
  std::string first;
  void same(uint64_t is, uint64_t want, const char* what = "a word", uint32_t block = 0, uint32_t round = 0, uint32_t thread = 0) {
    words++;
    if (is == want) return;
    if (!unlike++)
      first = ", first in block " + std::to_string(block) + " round " + std::to_string(round) + " thread " + std::to_string(thread) + ", " + what + ": " +
              std::to_string(is) + ", not " + std::to_string(want);
  }
  void say() const { fprintf(stderr, "%u words, %u unlike%s\n", words, unlike, first.c_str()); }
};

/* ---- answers: three warps in two blocks, each with other lanes that vote yes ---------------------------------------------------------------- */

constexpr uint32_t kBlocks = 2, kWidth = 96, kRounds = 8, kSets = 8;
// The lanes that vote yes, and by hand what follows from them.
constexpr uint32_t kYes[kSets] = {0, 0xFFFFFFFF, 1, 0x80000000, 0xFFFFFFFE, 0x7FFFFFFF, 0xAAAAAAAA, 0x00002000};
constexpr uint32_t kAnyOf[kSets] = {0, 1, 1, 1, 1, 1, 1, 1}, kAllOf[kSets] = {0, 1, 0, 0, 0, 0, 0, 0};
constexpr int kNonzero[6] = {-7, 1, 256, INT_MIN, -1, 65536};
uint32_t set(uint32_t b, uint32_t r, uint32_t warp) { return (r + 3 * warp + b) % kSets; }

uint32_t got[kBlocks][kRounds][kWidth][3], evaluated[2][kBlocks][kWidth], more[kBlocks][kWidth];
void answers() {
  const uint32_t b = blockIdx.x, t = T, lane = t % 32, warp = t / 32;
  for (uint32_t r = 0; r < kRounds; ++r) {
    const int predicate = kYes[set(b, r, warp)] >> lane & 1 ? kNonzero[(t + r) % 6] : 0;
    uint32_t* const out = got[b][r][t];
    out[0] = uint32_t(__any_sync(kAll, (++evaluated[0][b][t], predicate)));
    out[1] = uint32_t(__all_sync(kAll, (++evaluated[1][b][t], predicate)));
    out[2] = __ballot_sync(kAll, predicate);  // as before
  }
  for (uint32_t i = 0; i < warp; ++i) more[b][t] += uint32_t(__any_sync(kAll, lane == i));  // each warp votes another number of times
}
void judge_answers() {
  emu::run_grid(kBlocks, kWidth, kShared, answers);
  Tally tally;
  for (uint32_t b = 0; b < kBlocks; ++b) {
    for (uint32_t r = 0; r < kRounds; ++r)
      for (uint32_t t = 0; t < kWidth; ++t) {
        const uint32_t s = set(b, r, t / 32);
        tally.same(got[b][r][t][0], kAnyOf[s], "any", b, r, t);
        tally.same(got[b][r][t][1], kAllOf[s], "all", b, r, t);
        tally.same(got[b][r][t][2], kYes[s], "ballot", b, r, t);
      }
    for (uint32_t t = 0; t < kWidth; ++t) {
      tally.same(evaluated[0][b][t], kRounds, "evaluations for any", b, 0, t);
      tally.same(evaluated[1][b][t], kRounds, "evaluations for all", b, 0, t);
      tally.same(more[b][t], t / 32, "more votes", b, 0, t);
    }
  }
  tally.say();
}

/* ---- calls that must stop --------------------------------------------------------------------------------------------------------------------- */

enum Op { kAny, kEvery };
const char* const kNames[] = {"__any_sync", "__all_sync"};
Op op;
int vote(uint32_t mask, int predicate) { return op == kAny ? __any_sync(mask, predicate) : __all_sync(mask, predicate); }
int other(uint32_t mask, int predicate) { return op == kAny ? __all_sync(mask, predicate) : __any_sync(mask, predicate); }

// The lane that calls, or none, as it is before a call that must not begin an exchange.
bool saved = false;
emu::Fiber* lane_before;
emu::State state_before;
emu::WarpFn fn_before;
emu::Lane operands_before;
void refused_vote(uint32_t mask) {
  if ((lane_before = emu::B.cur)) state_before = lane_before->state, fn_before = lane_before->fn, operands_before = lane_before->lane;
  saved = true;
  (void)vote(mask, 1);
}
void at_abort(int) {
  if (!saved) return;
  const emu::Fiber* const f = emu::B.cur;
  uint32_t things = f != lane_before;
  if (f && f == lane_before) things += (f->state != state_before) + (f->fn != fn_before) + (memcmp(&f->lane, &operands_before, sizeof f->lane) != 0);
  fprintf(stderr, "%u things changed\n", things);
}

constexpr uint32_t kLane = 37;  // lane 5 of the second warp. The first warp only votes.
uint32_t bad_mask;
int predicate_of_all;
void with_bad_mask() {
  if (T == kLane) bad_mask ? (void)vote(bad_mask, 1) : refused_vote(bad_mask);
  else (void)vote(kAll, 1);
}
void in_a_callback() {
  const uint32_t word = 0x5A5A5A5A;
  if (T >= 32) emu::warp_op([](emu::Lane* const*) { refused_vote(kAll); }, &word, 1);
}
void one_lane_at_the_block_barrier() {
  if (T == kLane) __syncthreads();
  else (void)vote(kAll, 1);
}
void one_lane_at_the_other_vote() { (void)(T == kLane ? other(kAll, predicate_of_all) : vote(kAll, predicate_of_all)); }
void one_lane_at_the_ballot() {
  if (T == kLane) (void)__ballot_sync(kAll, true);
  else (void)vote(kAll, 1);
}
void one_lane_at_syncwarp() {
  if (T == kLane) __syncwarp();
  else (void)vote(kAll, 1);
}
void launch(void (*kernel)()) { emu::run_grid(1, 64, kShared, kernel); }

// Not told apart, as the ballot's calls are not: the same vote at another place in the source.
uint32_t answer[64];
void a_lane_left_out() {
  const int others = op == kEvery;
  if (T != kLane) answer[T] = uint32_t(vote(kAll, others));
  else if (bad_mask) answer[T] = uint32_t(vote(bad_mask, !others));
}
void judge_left_out() {
  launch(a_lane_left_out);
  Tally tally;
  for (uint32_t t = 0; t < 64; ++t) tally.same(answer[t], t != kLane ? op == kEvery : bad_mask && op == kAny, "the answer", 0, 0, t);
  tally.say();
}
void at_two_places() { answer[T] = uint32_t(T == kLane ? vote(kAll, 1) : op == kAny ? __any_sync(kAll, 1) : __all_sync(kAll, 1)); }
void judge_two_places() {
  launch(at_two_places);
  Tally tally;
  for (uint32_t t = 0; t < 64; ++t) tally.same(answer[t], 1, "the answer", 0, 0, t);
  tally.say();
}

/* ---- a vote is no fence: one lane writes and one of the same warp reads ------------------------------------------------------------------------- */

constexpr uint32_t kWriter = 3, kReader = 5, kWord = 21, kTag = 0x31415926, kBefore = 0x11111111;
volatile uint32_t* const s = (volatile uint32_t*)region;  // volatile: each access in the source is one access of four bytes at every level
alignas(128) volatile uint32_t g[32];
bool in_global;
uint32_t read_back;
volatile uint32_t* cell() { return in_global ? g + kWord : s + kWord; }
void write_it() {
  if (T == kWriter) *cell() = kTag;
}
void read_it() {
  if (T == kReader) read_back = *cell();
}
void write_vote_read() { write_it(), (void)vote(kAll, 1), read_it(); }
void read_vote_write() { read_it(), (void)vote(kAll, 1), write_it(); }
void write_vote_fence_read() { write_it(), (void)vote(kAll, 1), __syncwarp(), read_it(); }
void write_fence_vote_read() { write_it(), __syncwarp(), (void)vote(kAll, 1), read_it(); }
struct Order {
  const char* name;
  void (*kernel)();
  bool fence, reads_late;
};
const Order kOrders[] = {{"write, vote, read", write_vote_read, false, true},
                         {"read, vote, write", read_vote_write, false, false},
                         {"write, vote, __syncwarp, read", write_vote_fence_read, true, true},
                         {"write, __syncwarp, vote, read", write_fence_vote_read, true, true}};
void judge_order(const Order& o) {
  g[kWord] = kBefore;
  check_global(g, sizeof g);
  emu::run_grid(1, 32, kShared, o.kernel);
  Tally tally;
  tally.same(read_back, o.reads_late ? kTag : in_global ? kBefore : 0xCDCDCDCD);  // a block starts with 0xCD
  if (kChecked) tally.same(shared_accesses(), in_global ? 0 : 2), tally.same(global_accesses(), in_global ? 2 : 0);
  tally.say();
}
std::string race(bool reads) {
  const uint32_t now = reads ? kReader : kWriter, before = reads ? kWriter : kReader;
  return std::string("cuda_emu: a data race in ") + (in_global ? "global" : "shared") + " memory at byte " + std::to_string(4 * kWord) + ": no barrier orders this " +
         (reads ? "read and the write" : "write and the read") + " by thread " + std::to_string(before) + " (block 0.0.0)" + (in_global ? "; global registration 0" : "") +
         " (block 0.0.0, thread " + std::to_string(now) + ", warp 0, lane " + std::to_string(now) + ")\n";
}

/* ---- one process for each ------------------------------------------------------------------------------------------------------------------------- */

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
    signal(SIGABRT, at_abort);
    emu::shared_region(region, sizeof region);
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
  fprintf(stderr, "%s, %s: ends with %d, not %d\n got  %s\n want %s\n", name.c_str(), order, end, want_end, said.c_str(), want.c_str());
}
// `began` is false where the call must stop before it begins an exchange.
void stops(const char* name, const std::function<void()>& body, const std::string& says, const char* place, bool began) {
  expect(std::string(kNames[op]) + ", " + name, "ascending",
         [&body] {
           body();
           fputs("the call came back\n", stderr);
           _exit(3);
         },
         "cuda_emu: " + says + " (" + place + ")\n" + (began ? "" : "0 things changed\n"), -SIGABRT);
}
}  // namespace

int main() {
  emu::require_build();
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"})
    expect("answers", order, judge_answers, "5184 words, 0 unlike\n", 0);
  const char *const host = "block 0.0.0, thread 0, warp 0, lane 0", *const lane = "block 0.0.0, thread 37, warp 1, lane 5";
  for (const Op each : {kAny, kEvery}) {
    op = each;
    const std::string outside = std::string(kNames[op]) + " outside a running lane", part = "the mask of a vote does not have the calling lane",
                      other = "the lanes in the mask of a vote, shuffle, reduction or match are at different instructions";
    stops("on the host", [] { refused_vote(kAll); }, outside, host, false);
    stops("on the host with a part of the mask", [] { refused_vote(1); }, outside, host, false);
    stops("on the host behind a launch", [] { launch([] {}), refused_vote(kAll); }, outside, "block 1.1.1, thread 0, warp 0, lane 0", false);
    stops("in a callback of the scheduler", [] { launch(in_a_callback); }, outside, "block 0.0.0, thread 63, warp 1, lane 31", false);
    for (const uint32_t mask : {0u, 0x7FFFFFFFu, 0x0000FFFFu}) {
      bad_mask = mask;
      stops("a part of the mask", [] { launch(with_bad_mask); }, mask ? other : part, lane, mask != 0);
    }
    // The others name it too, and go on without it when it has ended. Its own vote is the one that differs.
    for (const uint32_t mask : {0u, 1u << kLane % 32}) {
      bad_mask = mask;
      expect(std::string(kNames[op]) + (mask ? ", a lane that votes alone" : ", a lane that has ended"), "ascending", judge_left_out, "64 words, 0 unlike\n", 0);
    }
    stops("a lane at the block barrier", [] { launch(one_lane_at_the_block_barrier); }, "a warp instruction this lane does not take part in", lane, true);
    for (const int predicate : {1, 0}) {  // any and all agree on both
      predicate_of_all = predicate;
      stops("a lane at the other vote", [] { launch(one_lane_at_the_other_vote); }, "the lanes of a warp are at different instructions", lane, true);
    }
    stops("a lane at the ballot", [] { launch(one_lane_at_the_ballot); }, "the lanes of a warp are at different instructions", lane, true);
    stops("a lane at __syncwarp", [] { launch(one_lane_at_syncwarp); }, "__syncwarp named lanes wait at different instructions", lane, true);
    expect(std::string(kNames[op]) + ", two places", "ascending", judge_two_places, "64 words, 0 unlike\n", 0);
    for (const Order& o : kOrders)
      for (const bool global : {false, true}) {
        in_global = global;
        const bool stopped = kChecked && !o.fence;
        expect(std::string(kNames[op]) + ", " + o.name + (global ? ", global" : ", shared"), "ascending", [&o] { judge_order(o); },
               stopped ? race(o.reads_late) : kChecked ? "3 words, 0 unlike\n" : "1 words, 0 unlike\n", stopped ? -SIGABRT : 0);
      }
  }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
