// SPDX-License-Identifier: Apache-2.0
// The votes and the shuffles of the program and of its shared library. The lanes of a warp meet at the same one of both sides, and never at two different ones.
// Every run is a process of its own, and its whole output and its exit code or signal are compared. Synthetic CPU test: no claim about a device.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>

#include "api.h"
#include "cuda_builtins.h"
#include "operations.h"

namespace {
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
#else
constexpr bool kChecked = false;
#endif
constexpr uint32_t kFull = 0xFFFFFFFF, kShared128 = 128, kBlocks = 2, kWidth = 64, kSides = 5, kRounds = 3;
alignas(128) uint8_t region[kShared128 + 4096];
#define T threadIdx.x
const char* const kNames[kOps] = {"any", "all", "xor", "up", "index", "down", "ballot"};
uint32_t operation(bool library, Op op, Type type, uint32_t mask, uint32_t word, uint32_t by) {
  return library ? library_operation(op, type, mask, word, by) : program_operation(op, type, mask, word, by);
}

/* ---- the same operation on both sides ---- */

constexpr uint32_t kOfLibrary[kSides] = {0, 0xFFFFFFFF, 0xAAAAAAAA, 0x00000020, 0xFFFF0000};  // the lanes that call the library's
constexpr uint32_t kYes[4] = {0xFFFFFFFF, 0, 0x00000400, 0xFFFFFFFE};                         // the lanes that vote yes
constexpr uint32_t kBy[kRounds][3] = {{1, 1, 1}, {16, 31, 0}, {31, 33, 31}};                  // xor, up and down. 33 up is 1
uint32_t yes(uint32_t b, uint32_t warp, uint32_t side, uint32_t r) { return kYes[(b + warp + side + r) % 4]; }
uint32_t by(Op op, uint32_t r, uint32_t side, uint32_t lane) {
  return op == kXor ? kBy[r][0] : op == kUp ? kBy[r][1] : op == kDown ? kBy[r][2] : (5 * lane + 7 * r + side) % 32;
}
uint32_t word_of(Op op, Type type, uint32_t b, uint32_t warp, uint32_t side, uint32_t r, uint32_t lane) {
  if (op <= kAll) return (yes(b, warp, side, r) >> lane) & 1 ? 0x80000000u >> (lane % 3) : 0;
  return (type == kFloat ? 0x7F800001u : 0x91234567u) + 0x10000u * (2 * b + warp) + 0x100u * (kRounds * side + r) + lane;  // the floats are NaN with a payload
}
uint32_t got[kBlocks][kShared][kTypes][kSides][kRounds][kWidth];
void both_sides() {
  const uint32_t b = blockIdx.x, t = T, lane = t % 32;
  for (int op = 0; op < kShared; ++op)
    for (int type = 0; type < kTypes; ++type)
      for (uint32_t side = 0; side < kSides; ++side)
        for (uint32_t r = 0; r < kRounds; ++r)
          got[b][op][type][side][r][t] = operation((kOfLibrary[side] >> lane) & 1, Op(op), Type(type), kFull, word_of(Op(op), Type(type), b, t / 32, side, r, lane),
                                                   by(Op(op), r, side, lane));
}
uint32_t expected(Op op, Type type, uint32_t b, uint32_t warp, uint32_t side, uint32_t r, uint32_t lane) {
  const uint32_t o = by(op, r, side, lane) % 32;
  switch (op) {
    case kAny: return yes(b, warp, side, r) != 0;
    case kAll: return yes(b, warp, side, r) == kFull;
    case kXor: return word_of(op, type, b, warp, side, r, lane ^ o);
    case kUp: return word_of(op, type, b, warp, side, r, lane < o ? lane : lane - o);
    case kDown: return word_of(op, type, b, warp, side, r, lane + o > 31 ? lane : lane + o);
    default: return word_of(op, type, b, warp, side, r, o);
  }
}
void judge() {
  emu::run_grid(kBlocks, kWidth, kShared128, both_sides);
  uint32_t words = 0, unlike = 0;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (int op = 0; op < kShared; ++op)
      for (int type = 0; type < kTypes; ++type)
        for (uint32_t side = 0; side < kSides; ++side)
          for (uint32_t r = 0; r < kRounds; ++r)
            for (uint32_t t = 0; t < kWidth; ++t) ++words, unlike += got[b][op][type][side][r][t] != expected(Op(op), Type(type), b, t / 32, side, r, t % 32);
  fprintf(stderr, "%u words, %u unlike\n", words, unlike);
}

/* ---- calls that stop, and the order of memory ---- */

constexpr uint32_t kLane = 37;  // lane 5 of the second warp
Op op_now, op_of_lane;
bool lane_in_library, fence;
uint32_t mask_now;
void two_operations() { (void)(T == kLane ? operation(lane_in_library, op_of_lane, kInt, kFull, 1, 1) : operation(!lane_in_library, op_now, kInt, kFull, 1, 1)); }
void part_of_the_mask() { (void)operation(true, op_now, kInt, T == kLane ? 0xFFFF : kFull, 1, 1); }
void two_offsets() { (void)operation(T % 2, op_now, kInt, kFull, 1, T == 5 ? 2 : 1); }
volatile uint32_t* const word = (volatile uint32_t*)region;
uint32_t read_back;
void write_meet_read() {
  if (T == 3) word[21] = 7;
  (void)operation(T % 4 < 2, op_now, kInt, kFull, 1, 1);
  if (fence) __syncwarp();
  if (T == 5) read_back = word[21];
}

/* ---- one process for each ---- */

uint32_t cases = 0, wrong = 0;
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
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    prctl(PR_SET_DUMPABLE, 0);
    alarm(20);
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    unsetenv("CUDA_EMU_BLOCK_ORDER");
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
  for (size_t at; (at = said.find(" (code 0x")) != std::string::npos;) said.erase(at, said.find(')', at) + 1 - at);
  cases++;
  if (said == want && end == want_end) return;
  wrong++;
  fprintf(stderr, "%s, %s: ends with %d, not %d\n got  %s\n want %s\n", name.c_str(), order, end, want_end, said.c_str(), want.c_str());
}
void stops(const std::string& name, const std::function<void()>& body, const std::string& says) { expect(name, "ascending", body, "cuda_emu: " + says, -SIGABRT); }
}  // namespace

int main() {
  emu::require_build();
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"}) expect("both sides", order, judge, "34560 words, 0 unlike\n", 0);
  const std::string lane = " (block 0.0.0, thread 37, warp 1, lane 5)\n";
  for (const bool library : {false, true})
    for (int one = 0; one < kOps; ++one)
      for (int others = 0; others < kOps; ++others) {
        if (one == others) continue;
        lane_in_library = library, op_of_lane = Op(one), op_now = Op(others);
        stops(std::string("one lane at ") + kNames[one] + (library ? " of the library, the others at " : " of the program, the others at ") + kNames[others],
              [] { emu::run_grid(1, 64, kShared128, two_operations); }, "the lanes of a warp are at different instructions" + lane);
      }
  const char* const part[kOps] = {"__any_sync over part of a warp", "__all_sync over part of a warp", "a shuffle over part of a warp", "a shuffle over part of a warp",
                                  "a shuffle over part of a warp", "a down shuffle over part of a warp", "a ballot over part of a warp"};
  for (int op = 0; op < kOps; ++op) {
    op_now = Op(op);
    stops(std::string(kNames[op]) + " of the library, part of the mask", [] { emu::run_grid(1, 64, kShared128, part_of_the_mask); }, part[op] + lane);
    stops(std::string(kNames[op]) + " of the library on the host", [] { (void)operation(true, op_now, kInt, kFull, 1, 1); },
          std::string(op == kAny ? "__any_sync" : op == kAll ? "__all_sync" : "a warp instruction") + " outside a running lane (block 0.0.0, thread 0, warp 0, lane 0)\n");
  }
  for (const Op op : {kXor, kUp, kDown}) {
    op_now = op;
    stops(std::string(kNames[op]) + " of both sides, two offsets", [] { emu::run_grid(1, 32, kShared128, two_offsets); },
          std::string(op == kDown ? "a down shuffle's" : "a shuffle's") + " lanes disagree on the offset (block 0.0.0, thread 31, warp 0, lane 31)\n");
  }
  for (int op = 0; op < kShared; ++op)
    for (const bool fenced : {false, true}) {
      op_now = Op(op), fence = fenced;
      const bool stopped = kChecked && !fenced;
      expect(std::string("write, ") + kNames[op] + (fenced ? ", __syncwarp, read" : ", read"), "ascending",
             [] {
               emu::run_grid(1, 32, kShared128, write_meet_read);
               fprintf(stderr, "read %u\n", read_back);
             },
             stopped ? "cuda_emu: a data race in shared memory at byte 84: no barrier orders this read and the write by thread 3 (block 0.0.0) "
                       "(block 0.0.0, thread 5, warp 0, lane 5)\n"
                     : "read 7\n",
             stopped ? -SIGABRT : 0);
    }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
