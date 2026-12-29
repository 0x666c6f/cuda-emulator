// SPDX-License-Identifier: Apache-2.0
// Four ballots, with an int and a bool, in the program and in a shared library. The lanes of a warp meet at them in every mix, and not with an any.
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
#include "ballots.h"
#include "cuda_builtins.h"

namespace {
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
#else
constexpr bool kChecked = false;
#endif
constexpr uint32_t kShared = 128, kBlocks = 2, kWidth = 64, kRounds = 12, kBallots = 4;
alignas(128) uint8_t region[kShared + 4096];
#define T threadIdx.x

uint32_t (*const kBallot[kBallots])(float) = {program_int, program_bool, library_int, library_bool};
const char* const kNames[kBallots] = {"the program's int", "the program's bool", "the library's int", "the library's bool"};

/* ---- all lanes at a ballot ---- */

constexpr uint32_t kYes[5] = {0xFFFFFFFF, 0x80000001, 0, 0x0F0F3355, 0xFFFFFFFE};
uint32_t yes(uint32_t b, uint32_t r, uint32_t warp) { return kYes[(b + r + 2 * warp) % 5]; }
// Rounds 0 to 3 have one ballot for the warp. Then the four are mixed in turn, and in the last four rounds lane 5 alone is at another one.
uint32_t which(uint32_t r, uint32_t lane) { return r < 4 ? r : r < 8 ? (lane + r) % 4 : (lane == 5 ? r + 1 + r / 11 : r) % 4; }
uint32_t got[kBlocks][kRounds][kWidth][2];
void ballots() {
  const uint32_t b = blockIdx.x, t = T;
  for (uint32_t r = 0; r < kRounds; ++r) {
    const bool says_yes = (yes(b, r, t / 32) >> (t % 32)) & 1;
    got[b][r][t][0] = kBallot[which(r, t % 32)](says_yes ? 1.5f : 0);
    got[b][r][t][1] = kBallot[which(r, t % 32)](says_yes ? 0.5f : 0);  // no bit from a lane whose ballot has an int
  }
}
void judge() {
  emu::run_grid(kBlocks, kWidth, kShared, ballots);
  uint32_t words = 0, unlike = 0;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t r = 0; r < kRounds; ++r)
      for (uint32_t t = 0; t < kWidth; ++t) {
        uint32_t with_bool = 0;
        for (uint32_t lane = 0; lane < 32; ++lane) with_bool |= (which(r, lane) & 1) << lane;
        const uint32_t s = yes(b, r, t / 32);
        words += 2;
        unlike += (got[b][r][t][0] != s) + (got[b][r][t][1] != (s & with_bool));
      }
  fprintf(stderr, "%u words, %u unlike\n", words, unlike);
}

/* ---- a warp at two instructions, no lane, and the order of memory ---- */

constexpr uint32_t kLane = 37;  // lane 5 of the second warp
uint32_t ballot_now;
bool any_of_library, fence;
void ballot_and_any() {
  if (T == kLane) (void)(any_of_library ? library_any(1) : program_any(1));
  else (void)kBallot[ballot_now](1);
}
volatile uint32_t* const word = (volatile uint32_t*)region;
uint32_t read_back;
void write_ballot_read() {
  if (T == 3) word[21] = 7;
  (void)kBallot[T % 4](1);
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
}  // namespace

int main() {
  emu::require_build();
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"}) expect("ballots", order, judge, "3072 words, 0 unlike\n", 0);
  for (const bool library : {false, true})
    for (uint32_t i = 0; i < kBallots; ++i) {
      any_of_library = library, ballot_now = i;
      expect(std::string(kNames[i]) + (library ? ", and the library's any" : ", and the program's any"), "ascending",
             [] { emu::run_grid(1, 64, kShared, ballot_and_any); },
             "cuda_emu: the lanes of a warp are at different instructions (block 0.0.0, thread 37, warp 1, lane 5)\n", -SIGABRT);
    }
  for (uint32_t i = 0; i < kBallots; ++i)
    expect(std::string(kNames[i]) + " on the host", "ascending", [i] { (void)kBallot[i](1); },
           "cuda_emu: a warp instruction outside a running lane (block 0.0.0, thread 0, warp 0, lane 0)\n", -SIGABRT);
  for (const bool fenced : {false, true}) {
    fence = fenced;
    const bool stopped = kChecked && !fenced;
    expect(fenced ? "write, ballot, __syncwarp, read" : "write, ballot, read", "ascending",
           [] {
             emu::run_grid(1, 32, kShared, write_ballot_read);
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
