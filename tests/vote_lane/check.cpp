// SPDX-License-Identifier: Apache-2.0
// The votes and the shuffles where no lane runs, and lanes of a warp at different ones. The first must stop before a lane's state is read or written. The second
// must stop where the instructions differ, and only there: the two ballots, one with an int and one with a bool in another file, are one instruction.
//
// Only for headers that have the check: without it these calls have no defined end. source.py reads that from the text, and CTest runs this only behind it.
// Every run is a process of its own, and its whole output and its exit code or signal are compared. Synthetic CPU test: no claim about a device's order or time.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>
#include <thread>

#define CUDA_EMU_ENABLE_BALLOT_INT
#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_ALL_SYNC
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#define CUDA_EMU_ENABLE_SYNCTHREADS_COUNT
#define CUDA_EMU_ENABLE_SYNCTHREADS_AND
#include "api.h"
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

uint32_t default_ballot(uint32_t mask, int predicate, uint32_t& evaluated);  // default.cpp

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
alignas(128) thread_local uint8_t region[kShared + 4096];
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

enum Op { kInt, kBool, kAny, kEvery, kXor, kUp, kWarpOps, kOr = kWarpOps, kCount, kAnd, kSyncwarp, kSyncthreads, kOps };
const char* const kNames[kOps] = {"ballot, int", "ballot, bool", "any", "all", "xor shuffle", "up shuffle", "or", "count", "and", "__syncwarp", "__syncthreads"};
// Each at one place in the source.
uint32_t issue(Op op, uint32_t mask, int predicate, uint32_t& evaluated) {
  switch (op) {
    case kInt: return __ballot_sync(mask, (++evaluated, predicate));
    case kBool: return default_ballot(mask, predicate, evaluated);
    case kAny: return uint32_t(__any_sync(mask, (++evaluated, predicate)));
    case kEvery: return uint32_t(__all_sync(mask, (++evaluated, predicate)));
    case kXor: return uint32_t(__shfl_xor_sync(mask, (++evaluated, predicate), 1));
    case kUp: return uint32_t(__shfl_up_sync(mask, (++evaluated, predicate), 1));
    case kOr: return uint32_t(__syncthreads_or((++evaluated, predicate)));
    case kCount: return uint32_t(__syncthreads_count((++evaluated, predicate)));
    case kAnd: return uint32_t(__syncthreads_and((++evaluated, predicate)));
    case kSyncwarp: __syncwarp(mask); return 0;
    default: __syncthreads(); return 0;
  }
}

/* ---- where lanes run: three warps in two blocks and two launches ---------------------------------------------------------------------------------- */

constexpr uint32_t kLaunches = 2, kBlocks = 2, kWidth = 96, kRounds = 8, kWords = kSyncwarp + 1;  // the last word: a ballot in both files at once
constexpr uint32_t kYes[8] = {0, 0xFFFFFFFF, 1, 0x80000000, 0xFFFFFFFE, 0x7FFFFFFF, 0xAAAAAAAA, 0x00002000};
constexpr int kNonzero[5] = {-7, 1, 256, -2147483647 - 1, 65536};
uint32_t set(uint32_t l, uint32_t b, uint32_t r, uint32_t warp) { return r == 7 ? kAll : kYes[(r + 3 * warp + b + 5 * l) % 8]; }
int predicate_of(uint32_t l, uint32_t b, uint32_t r, uint32_t t) { return (set(l, b, r, t / 32) >> (t % 32)) & 1 ? kNonzero[(t + r) % 5] : 0; }
// Which lanes of the last word are at the ballot of this file.
constexpr uint32_t kHere[kRounds] = {0x0000FFFF, 0xAAAAAAAA, 1, 0x7FFFFFFF, 0, 0xFFFFFFFF, 0x00100000, 0xF0F0F0F0};

struct Results {
  uint32_t word[kLaunches][kBlocks][kRounds][kWidth][kWords], evaluated[kWidth];
};
void legal_kernel(Results& to, uint32_t l) {
  const uint32_t b = blockIdx.x, t = T;
  uint32_t& n = to.evaluated[t];
  for (uint32_t r = 0; r < kRounds; ++r) {
    const int p = predicate_of(l, b, r, t);
    uint32_t* const out = to.word[l][b][r][t];
    for (int op = 0; op < kSyncwarp; ++op) out[op] = issue(Op(op), kAll, p, n);
    out[kSyncwarp] = issue((kHere[r] >> (t % 32)) & 1 ? kInt : kBool, kAll, p, n);
  }
}
uint32_t expected(uint32_t l, uint32_t b, uint32_t r, uint32_t t, uint32_t op) {
  const uint32_t warp = t / 32, s = set(l, b, r, warp);
  uint32_t votes = 0;
  for (uint32_t w = 0; w < kWidth / 32; ++w) votes += uint32_t(__builtin_popcount(set(l, b, r, w)));
  switch (op) {
    case kAny: return s != 0;
    case kEvery: return s == kAll;
    case kXor: return uint32_t(predicate_of(l, b, r, t ^ 1));
    case kUp: return uint32_t(predicate_of(l, b, r, t % 32 ? t - 1 : t));
    case kOr: return votes != 0;
    case kCount: return votes;
    case kAnd: return votes == kWidth;
    default: return s;
  }
}
void run_legal(Results& to) {
  emu::shared_region(region, sizeof region);
  for (uint32_t l = 0; l < kLaunches; ++l) emu::run_grid(kBlocks, kWidth, kShared, [&to, l] { legal_kernel(to, l); });
}
void judge(const Results& is) {
  Tally tally;
  for (uint32_t l = 0; l < kLaunches; ++l)
    for (uint32_t b = 0; b < kBlocks; ++b)
      for (uint32_t r = 0; r < kRounds; ++r)
        for (uint32_t t = 0; t < kWidth; ++t)
          for (uint32_t op = 0; op < kWords; ++op) tally.same(is.word[l][b][r][t][op], expected(l, b, r, t, op), op < kSyncwarp ? kNames[op] : "two files", b, r, t);
  for (uint32_t t = 0; t < kWidth; ++t) tally.same(is.evaluated[t], kLaunches * kBlocks * kRounds * kWords, "evaluations", 0, 0, t);
  tally.say();
}
Results results[2];
void legal() { run_legal(results[0]), judge(results[0]); }
void legal_on_two_hosts() {
  std::thread first([] { run_legal(results[0]); }), second([] { run_legal(results[1]); });
  first.join();
  second.join();
  judge(results[0]);
  judge(results[1]);
}
void launch(void (*kernel)()) { emu::run_grid(1, 64, kShared, kernel); }

/* ---- where no lane runs ----------------------------------------------------------------------------------------------------------------------------- */

enum Where { kBefore, kBehind, kThread, kInside, kCallback, kWheres };
const char* const kWhere[kWheres] = {"on the host", "on the host behind a launch", "on a host thread without a launch", "on a host thread that a lane started", "in a callback"};
Op op_now;
uint32_t mask_now;

// What is there before the call: the current lane, and all lanes that the callback has.
bool saved = false;
emu::Fiber* cur_before;
emu::State state_before;
emu::WarpFn fn_before;
const void* barrier_before;
emu::Lane* const* lanes = nullptr;
emu::Lane lanes_before[32];
uint64_t launches_before;
thread_local uint32_t evaluations = 0;
void save() {
  if ((cur_before = emu::B.cur)) state_before = cur_before->state, fn_before = cur_before->fn, barrier_before = cur_before->barrier;
  for (uint32_t i = 0; lanes && i < 32; ++i) lanes_before[i] = *lanes[i];
  launches_before = emu::launch_count();
  saved = true;
}
void at_abort(int) {
  if (!saved) return;
  const emu::Fiber* const f = emu::B.cur;
  uint32_t things = (f != cur_before) + (emu::launch_count() != launches_before);
  if (f && f == cur_before) things += (f->state != state_before) + (f->fn != fn_before) + (f->barrier != barrier_before);
  for (uint32_t i = 0; lanes && i < 32; ++i) things += memcmp(lanes[i], &lanes_before[i], sizeof lanes_before[i]) != 0;
  fprintf(stderr, "%u things changed, %u evaluations\n", things, evaluations);
}
void no_lane_runs() {
  save();
  (void)issue(op_now, mask_now, 1, evaluations);
}
// It writes to the current lane before it stops: the comparison sees that.
void writes_first() {
  save();
  emu::B.cur->lane.in[0] ^= 1;
  emu::stop("a stand-in");
}
void (*in_callback)();
void callback(emu::Lane* const* l) { lanes = l, in_callback(); }
void at_the_callback() {
  const uint32_t word = 0x5A5A5A5A;
  if (T >= 32) emu::warp_op(callback, &word, 1);  // the first warp has ended or has not
}
void on_a_thread() { std::thread(no_lane_runs).join(); }
void at(Where where) {
  switch (where) {
    case kBefore: return no_lane_runs();
    case kBehind: return launch([] {}), no_lane_runs();
    case kThread: return launch([] {}), on_a_thread();
    case kInside: return launch([] { if (T == 37) on_a_thread(); });
    default: return in_callback = no_lane_runs, launch(at_the_callback);
  }
}

/* ---- lanes of a warp at two instructions ---------------------------------------------------------------------------------------------------------------- */

constexpr uint32_t kLane = 37;  // lane 5 of the second warp
Op op_of_lane, op_of_others;
uint32_t uncounted, answer[64];
void at_two_instructions() { answer[T] = issue(T == kLane ? op_of_lane : op_of_others, kAll, 1, uncounted); }
void judge_ballots() {
  launch(at_two_instructions);
  Tally tally;
  for (uint32_t t = 0; t < 64; ++t) tally.same(answer[t], kAll, "the ballot", 0, 0, t);
  tally.say();
}
// Not told apart, and so not claimed: the same instruction at another place, here also in another round of a loop.
void at_other_places() {
  uint32_t sum = 0;
  if (T == kLane)
    for (uint32_t i = 0; i < 2; ++i) sum += __ballot_sync(kAll, 1) == kAll;
  else sum += (__ballot_sync(kAll, 1) == kAll) + (__ballot_sync(kAll, 1) == kAll);
  answer[T] = sum;
}
void judge_places() {
  launch(at_other_places);
  Tally tally;
  for (uint32_t t = 0; t < 64; ++t) tally.same(answer[t], 2, "two ballots", 0, 0, t);
  tally.say();
}

/* ---- a ballot of two files is no fence ------------------------------------------------------------------------------------------------------------------- */

constexpr uint32_t kWriter = 3, kReader = 5, kWord = 21, kTag = 0x31415926;
alignas(128) volatile uint32_t g[32];
bool in_global, fence;
uint32_t read_back;
volatile uint32_t* cell() { return (in_global ? g : (volatile uint32_t*)region) + kWord; }
void write_ballot_read() {
  if (T == kWriter) *cell() = kTag;
  (void)issue(T % 2 ? kInt : kBool, kAll, 1, uncounted);
  if (fence) __syncwarp();
  if (T == kReader) read_back = *cell();
}
void judge_order() {
  check_global(g, sizeof g);
  emu::run_grid(1, 32, kShared, write_ballot_read);
  Tally tally;
  tally.same(read_back, kTag);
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
void stops(const std::string& name, const std::function<void()>& body, const std::string& says) {
  expect(name, "ascending",
         [&body] {
           body();
           fputs("the call came back\n", stderr);
           _exit(3);
         },
         "cuda_emu: " + says, -SIGABRT);
}
std::string no_lane(Op op) {
  const std::string votes[] = {"__any_sync", "__all_sync"}, block[] = {"__syncthreads_or", "__syncthreads_count", "__syncthreads_and"};
  if (op == kAny || op == kEvery) return votes[op - kAny] + " outside a running lane";
  if (op >= kOr && op <= kAnd) return block[op - kOr] + " outside a running block";
  if (op == kSyncwarp) return "__syncwarp outside a running warp";
  if (op == kSyncthreads) return "__syncthreads outside a running block";
  return "a warp instruction outside a running lane";
}
}  // namespace

int main() {
  emu::require_build();
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"}) expect("values", order, legal, "30816 words, 0 unlike\n", 0);
  expect("values on two hosts", "ascending", legal_on_two_hosts, "30816 words, 0 unlike\n30816 words, 0 unlike\n", 0);

  const char* const places[kWheres] = {"block 0.0.0, thread 0, warp 0, lane 0", "block 1.1.1, thread 0, warp 0, lane 0", "block 0.0.0, thread 0, warp 0, lane 0",
                                       "block 0.0.0, thread 0, warp 0, lane 0", "block 0.0.0, thread 63, warp 1, lane 31"};
  for (int where = 0; where < kWheres; ++where) {
    const auto call = [where] { at(Where(where)); };
    const std::string behind = std::string(" (") + places[where] + ")\n0 things changed, ";
    for (int op = 0; op < kOps; ++op) {
      op_now = Op(op), mask_now = kAll;
      stops(std::string(kNames[op]) + " " + kWhere[where], call, no_lane(op_now) + behind + (op < kSyncwarp ? "1" : "0") + " evaluations\n");
    }
    for (const Op op : {kInt, kBool}) {  // a wrong mask is told first, as before
      op_now = op, mask_now = 0xFFFF;
      stops(std::string(kNames[op]) + ", a part of the mask, " + kWhere[where], call, "a ballot over part of a warp" + behind + "1 evaluations\n");
    }
  }
  stops("a stand-in that writes first", [] { in_callback = writes_first, launch(at_the_callback); },
        std::string("a stand-in (") + places[kCallback] + ")\n1 things changed, 0 evaluations\n");

  for (int lane = 0; lane < kWarpOps; ++lane)
    for (int others = 0; others < kWarpOps; ++others) {
      if (lane == others) continue;
      op_of_lane = Op(lane), op_of_others = Op(others);
      const std::string name = std::string("one lane at ") + kNames[lane] + ", the others at " + kNames[others];
      if (lane <= kBool && others <= kBool) expect(name, "ascending", judge_ballots, "64 words, 0 unlike\n", 0);
      else stops(name, [] { launch(at_two_instructions); }, "the lanes of a warp are at different instructions (block 0.0.0, thread 37, warp 1, lane 5)\n");
    }
  expect("ballots at other places", "ascending", judge_places, "64 words, 0 unlike\n", 0);

  for (const bool global : {false, true})
    for (const bool fenced : {false, true}) {
      in_global = global, fence = fenced;
      const bool stopped = kChecked && !fenced;
      expect(std::string("write, ballot of two files, ") + (fenced ? "__syncwarp, " : "") + "read, " + (global ? "global" : "shared"), "ascending", judge_order,
             stopped ? race(true) : kChecked ? "3 words, 0 unlike\n" : "1 words, 0 unlike\n", stopped ? -SIGABRT : 0);
    }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
