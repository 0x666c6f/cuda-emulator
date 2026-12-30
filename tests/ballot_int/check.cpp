// SPDX-License-Identifier: Apache-2.0
// The ballot with an int for its predicate, beside the one of API 1 in default.cpp. Every run is a process of its own, and its whole output and its exit
// code or signal are compared. Synthetic CPU test: no claim about a device's order or time.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>
#include <type_traits>

#define CUDA_EMU_ENABLE_BALLOT_INT
#define CUDA_EMU_ENABLE_ANY_SYNC
#include "api.h"
#include "ballot.h"

#ifndef BALLOT_FAULT  // verify.py: a faulty header has another type
static_assert(std::is_same<decltype(&__ballot_sync), uint32_t (*)(uint32_t, int)>::value, "CUDA's type");
#endif

namespace {
constexpr uint32_t kShared = 128, kSeconds = 20;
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

/* ---- values: three warps in two blocks, each with other lanes that say yes -------------------------------------------------------------------- */

constexpr uint32_t kBlocks = 2, kWidth = 96, kSets = 8;
constexpr uint32_t kYes[kSets] = {0, 0xFFFFFFFF, 1, 0x80000000, 0xFFFFFFFE, 0x7FFFFFFF, 0xAAAAAAAA, 0x00002000};
// By hand, in the order of ballot_of: 0.5f, -0.75f, just below 1.0, 1LL << 32, 0, -0.0f, false;
// 1.5f, -1.0f, 2147483520.0f, (1LL << 32) + 2, INT_MIN, 256, 0x80000000u, true.
constexpr bool kInt[kWitnesses] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
constexpr bool kBool[kWitnesses] = {1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
uint32_t set(uint32_t b, uint32_t w, uint32_t warp) { return kYes[(w + 3 * warp + b) % kSets]; }

uint32_t got[kBlocks][kWitnesses][kWidth][2];
void values() {
  const uint32_t b = blockIdx.x, t = T;
  for (uint32_t w = 0; w < kWitnesses; ++w) {
    const bool says_yes = (set(b, w, t / 32) >> (t % 32)) & 1;
    got[b][w][t][0] = ballot_of(w, says_yes);
    got[b][w][t][1] = default_ballot_of(w, says_yes);
  }
}
void judge_values() {
  emu::run_grid(kBlocks, kWidth, kShared, values);
  Tally tally;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t w = 0; w < kWitnesses; ++w)
      for (uint32_t t = 0; t < kWidth; ++t) {
        tally.same(got[b][w][t][0], kInt[w] ? set(b, w, t / 32) : 0, "int", b, w, t);
        tally.same(got[b][w][t][1], kBool[w] ? set(b, w, t / 32) : 0, "bool", b, w, t);
      }
  tally.say();
}
void launch(void (*kernel)()) { emu::run_grid(1, 64, kShared, kernel); }

/* ---- a function: each argument once, a comma as it is, and an address ------------------------------------------------------------------------- */

template <int A, int B>
int pick(uint32_t x) {
  return x ? A : B;
}
uint32_t masks[64], predicates[64], result[64][3];
void as_a_function() {
  const uint32_t t = T;
  auto* volatile through = &__ballot_sync;
  result[t][0] = __ballot_sync((++masks[t], kAll), (++predicates[t], pick<-1, 0>(t & 1)));
  result[t][1] = through(kAll, a_half);
  result[t][2] = through(kAll, more);
}
void judge_function() {
  launch(as_a_function);
  Tally tally;
  for (uint32_t t = 0; t < 64; ++t) {
    tally.same(masks[t], 1, "evaluations of the mask", 0, 0, t);
    tally.same(predicates[t], 1, "evaluations of the predicate", 0, 0, t);
    tally.same(result[t][0], 0xAAAAAAAA, "odd lanes", 0, 0, t);
    tally.same(result[t][1], 0, "0.5f by the address", 0, 0, t);
    tally.same(result[t][2], kAll, "1.5f by the address", 0, 0, t);
  }
  tally.say();
}

// Lanes 0 to 15 are at the ballot of this file, the others at the one of default.cpp. The scheduler does not tell two places of one instruction apart, and the
// two files have the same instruction. Each lane's predicate is converted where it calls.
uint32_t both[64][2];
void in_two_files() {
  const uint32_t t = T;
  const bool here = t % 32 < 16;
  both[t][0] = here ? ballot_of(kHalf, true) : default_ballot_of(kHalf, true);
  both[t][1] = here ? ballot_of(kMore, true) : default_ballot_of(kMore, true);
}
void judge_two_files() {
  launch(in_two_files);
  Tally tally;
  for (uint32_t t = 0; t < 64; ++t) {
    tally.same(both[t][0], 0xFFFF0000, "0.5f", 0, 0, t);
    tally.same(both[t][1], kAll, "1.5f", 0, 0, t);
  }
  tally.say();
}

/* ---- calls that must stop, the same for both --------------------------------------------------------------------------------------------------- */

bool in_default;
uint32_t evaluated[2], uncounted[2];
uint32_t ballot(uint32_t mask, uint32_t (&n)[2]) { return uint32_t(in_default ? default_ballot_over(mask, n) : ballot_over(mask, n)); }

// The lane that calls, or none, as it is before a call that must not begin an exchange.
bool saved = false;
emu::Fiber* lane_before;
emu::State state_before;
emu::WarpFn fn_before;
emu::Lane operands_before;
void refused_ballot(uint32_t mask) {
  if ((lane_before = emu::B.cur)) state_before = lane_before->state, fn_before = lane_before->fn, operands_before = lane_before->lane;
  saved = true;
  ballot(mask, evaluated);
}
void at_abort(int) {
  if (!saved) return;
  const emu::Fiber* const f = emu::B.cur;
  uint32_t things = f != lane_before;
  if (f && f == lane_before) things += (f->state != state_before) + (f->fn != fn_before) + (memcmp(&f->lane, &operands_before, sizeof f->lane) != 0);
  fprintf(stderr, "%u things changed, %u and %u evaluations\n", things, evaluated[0], evaluated[1]);
}

constexpr uint32_t kLane = 37;  // lane 5 of the second warp
uint32_t bad_mask;
void with_bad_mask() {
  if (T == kLane) bad_mask ? (void)ballot(bad_mask, uncounted) : refused_ballot(bad_mask);
  else ballot(kAll, uncounted);
}
uint32_t given[64];
void a_lane_left_out() {
  if (T != kLane) given[T] = ballot(kAll, uncounted);
  else if (bad_mask) given[T] = ballot(bad_mask, uncounted);
}
void judge_left_out() {
  launch(a_lane_left_out);
  uint32_t unlike = 0;
  for (uint32_t t = 0; t < 64; ++t) unlike += given[t] != (t < 32 ? kAll : t == kLane ? bad_mask : ~(1u << kLane % 32));
  fprintf(stderr, "64 words, %u unlike\n", unlike);
}
void one_lane_at_the_block_barrier() {
  if (T == kLane) __syncthreads();
  else ballot(kAll, uncounted);
}
void one_lane_at_any() {
  if (T == kLane) (void)__any_sync(kAll, 1);
  else ballot(kAll, uncounted);
}
void one_lane_at_syncwarp() {
  if (T == kLane) __syncwarp();
  else ballot(kAll, uncounted);
}

/* ---- one process for each ------------------------------------------------------------------------------------------------------------------------- */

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
  cases++;
  if (said == want && end == want_end) return;
  wrong++;
  fprintf(stderr, "%s, %s: ends with %d, not %d\n got  %s\n want %s\n", name.c_str(), order, end, want_end, said.c_str(), want.c_str());
}
// `began` is false where the call must stop before it begins an exchange.
void stops(const char* name, const std::function<void()>& body, const char* says, const char* place, bool began) {
  expect(std::string(in_default ? "bool, " : "int, ") + name, "ascending",
         [&body] {
           body();
           fputs("the call came back\n", stderr);
           _exit(3);
         },
         std::string("cuda_emu: ") + says + " (" + place + ")\n" + (began ? "" : "0 things changed, 1 and 1 evaluations\n"), -SIGABRT);
}
}  // namespace

int main() {
  emu::require_build();
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"}) expect("values", order, judge_values, "5760 words, 0 unlike\n", 0);
  expect("a function", "ascending", judge_function, "320 words, 0 unlike\n", 0);
  expect("two files", "ascending", judge_two_files, "128 words, 0 unlike\n", 0);
  const char* const lane = "block 0.0.0, thread 37, warp 1, lane 5";
  for (const bool each : {false, true}) {
    in_default = each;
    const char *const part = "the mask of a vote does not have the calling lane", *const other = "the lanes in the mask of a vote, shuffle, reduction or match are at different instructions";
    // With the full mask: tests/vote_lane.
    stops("no lane in the mask, on the host", [] { refused_ballot(0); }, "a vote outside a running lane", "block 0.0.0, thread 0, warp 0, lane 0", false);
    for (const uint32_t mask : {0u, 0x7FFFFFFFu, 0x0000FFFFu}) {
      bad_mask = mask;
      stops("a part of the mask", [] { launch(with_bad_mask); }, mask ? other : part, lane, mask != 0);
    }
    // The others name it too, and go on without it when it has ended.
    for (const uint32_t mask : {0u, 1u << kLane % 32}) {
      bad_mask = mask;
      expect(mask ? "a lane that votes alone" : "a lane that has ended", "ascending", judge_left_out, "64 words, 0 unlike\n", 0);
    }
    stops("a lane at the block barrier", [] { launch(one_lane_at_the_block_barrier); }, "a warp instruction this lane does not take part in", lane, true);
    stops("a lane at __any_sync", [] { launch(one_lane_at_any); }, "the lanes of a warp are at different instructions", lane, true);
    stops("a lane at __syncwarp", [] { launch(one_lane_at_syncwarp); }, "__syncwarp named lanes wait at different instructions", lane, true);
  }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
