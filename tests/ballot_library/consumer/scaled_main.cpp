// SPDX-License-Identifier: Apache-2.0
// emu::mma_gb10::e4m3 and p1::mma_mxf4_fragments of the program and of its shared library, with all 128 and all 32 selectors. The lanes of a warp meet at the
// same product with the same selectors of both sides, get the exact words, and never meet at two different ones. Every run is a process of its own, and its
// whole output and its exit code or signal are compared. Synthetic CPU test: no claim about a device.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>

#include "api.h"
#include "cuda_builtins.h"
#include "operations.h"
#include "products.h"
#include "rows.h"
#include "scaled_words.h"

namespace {
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
#else
constexpr bool kChecked = false;
#endif
constexpr uint32_t kFull = 0xFFFFFFFF, kWidth = 64, kBytes = 16 * kWidth, kSides = 5;
alignas(128) uint8_t region[kBytes + 4096];
#define T threadIdx.x
volatile uint32_t* const s = (volatile uint32_t*)region;
const char* const kFamily[2] = {"E4M3", "MXFP4"};
using scaled::Case;

const uint32_t kOfLibrary[kSides] = {0, 0xFFFFFFFF, 0xAAAAAAAA, 0x00000020, 0xFFFF0000};  // the lanes that call the library's
const char* const kSide[kSides] = {"all in the program", "all in the library", "odd lanes in the library", "lane 5 in the library", "the upper half in the library"};
bool of_library(uint32_t side) { return (kOfLibrary[side] >> (T % 32)) & 1; }
void multiply(bool library, bool mxfp4, uint32_t selector, Fragments& f) {
  if (mxfp4) library ? library_mxfp4(selector, f) : program_mxfp4(selector, f);
  else library ? library_e4m3(selector, f) : program_e4m3(selector, f);
}

/* ---- the words ---- */

bool mxfp4_now;
uint32_t side_now;
float got[kE4M3][kWidth][4];  // MXFP4 has a fourth of the selectors: with C small and large, and in both roundings
Case case_of(uint32_t i, uint32_t warp) { return {mxfp4_now, mxfp4_now ? i % kMxfp4 : i, warp, side_now, mxfp4_now && (i / kMxfp4) % 2 == 1}; }
void products() {
  for (uint32_t i = 0; i < kE4M3; ++i) {
    if (i % 64 == 0) {  // no lane is at a product when the rounding changes
      __syncthreads();
      if (T == 0) *program_rounding() = mxfp4_now ? i / 64 : 0;
      __syncthreads();
    }
    const Case t = case_of(i, T / 32);
    Fragments f = fragments(t, T % 32);
    multiply(of_library(side_now), mxfp4_now, t.selector, f);
    memcpy(got[i][T], f.c, 16);
  }
}
float want[kE4M3][kWidth][4];  // of mxfp4_now and side_now, once for all orders
uint32_t by_rounding;
void work_out() {
  by_rounding = 0;
  for (uint32_t i = 0; i < kE4M3; ++i)
    for (uint32_t t = 0; t < kWidth; ++t)
      for (uint32_t r = 0; r < 4; ++r) {
        const Case c = case_of(i, t / 32);
        const uint32_t row = t % 32 / 4 + 8 * (r / 2), column = 2 * (t % 4) + r % 2;
        want[i][t][r] = expected(c, row, column, mxfp4_now && i >= 64);
        const float other = expected(c, row, column, mxfp4_now && i < 64);
        by_rounding += memcmp(&want[i][t][r], &other, 4) != 0;
      }
}
void judge() {
  emu::run_grid(1, kWidth, kBytes, products);
  uint32_t words = 0, unlike = 0;
  for (uint32_t i = 0; i < kE4M3; ++i)
    for (uint32_t t = 0; t < kWidth; ++t)
      for (uint32_t r = 0; r < 4; ++r) ++words, unlike += memcmp(&got[i][t][r], &want[i][t][r], 4) != 0;
  fprintf(stderr, "%u words, %u unlike, the rounding matters: %s\n", words, unlike, by_rounding > 1000 ? "yes" : by_rounding ? "hardly" : "no");
}

/* ---- a warp at a product and at another instruction ---- */

void any_values(bool library, bool mxfp4, uint32_t selector) {
  Fragments f = scaled::fragments({mxfp4, selector, T / 32, 0, false}, T % 32);
  multiply(library, mxfp4, selector, f);
}
enum Other { kNeighbor, kFamilyOther, kFp16, kBf16, kVote, kXorShuffle, kVoteBallot, kRowLoad, kOthers };
const char* const kOther[kOthers] = {"the next selector", "the other family", "FP16", "BF16", "any", "xor", "ballot", "the row load"};
constexpr uint32_t kLane = 37;  // lane 5 of the second warp
bool lane_in_library, lane_multiplies;
uint32_t selector_now;
Other other_now;
void two_operations() {
  for (uint32_t i = 0; i < 4; ++i) s[4 * T + i] = i;
  __syncthreads();
  const bool mine = T == kLane, library = mine == lane_in_library;
  uint32_t r[4];
  float c[4] = {};
  const uint32_t a[4] = {}, b[2] = {};
  if (mine == lane_multiplies) return any_values(library, mxfp4_now, selector_now);
  switch (other_now) {
    case kNeighbor: return any_values(library, mxfp4_now, (selector_now + 1) % (mxfp4_now ? kMxfp4 : kE4M3));
    case kFamilyOther: return any_values(library, !mxfp4_now, 0);
    case kFp16: return library ? library_fp16(c, a, b) : program_fp16(c, a, b);
    case kBf16: return library ? library_bf16(c, a, b) : program_bf16(c, a, b);
    case kRowLoad: return library ? library_rows(r, s + 4 * T) : program_rows(r, s + 4 * T);
    default: {
      const Op op = other_now == kVote ? kAny : other_now == kXorShuffle ? kXor : kBallot;
      (void)(library ? library_operation(op, kInt, kFull, 1, 1) : program_operation(op, kInt, kFull, 1, 1));
    }
  }
}

/* ---- a product orders no memory ---- */

uint32_t read_back;
bool fence;
void store_multiply_read() {
  if (T == 3) s[21] = 7;
  any_values(of_library(side_now), mxfp4_now, 5);
  if (fence) __syncwarp();
  if (T == 5) read_back = s[21];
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
  for (const bool mxfp4 : {false, true})
    for (uint32_t side = 0; side < kSides; ++side) {
      mxfp4_now = mxfp4, side_now = side;
      work_out();
      for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"})
        expect(std::string(kFamily[mxfp4]) + ", " + kSide[side], order, judge, std::string("32768 words, 0 unlike, the rounding matters: ") + (mxfp4 ? "yes\n" : "no\n"), 0);
    }
  const auto refuses = [](bool library, bool multiplies, bool mxfp4, uint32_t selector, Other other) {
    lane_in_library = library, lane_multiplies = multiplies, mxfp4_now = mxfp4, selector_now = selector, other_now = other;
    const std::string product = std::string(kFamily[mxfp4]) + " " + std::to_string(selector);
    stops(std::string("one lane in the ") + (library ? "library" : "program") + " at " + (multiplies ? product : kOther[other]) + ", the others at " + (multiplies ? kOther[other] : product),
          [] { emu::run_grid(1, 64, kBytes, two_operations); }, "the lanes of a warp are at different instructions (block 0.0.0, thread 37, warp 1, lane 5)\n");
  };
  for (const bool mxfp4 : {false, true})
    for (uint32_t i = 0; i < (mxfp4 ? kMxfp4 : kE4M3); ++i) refuses(i % 2, true, mxfp4, i, kNeighbor);
  for (const bool library : {false, true})
    for (const bool multiplies : {false, true})
      for (const bool mxfp4 : {false, true})
        for (int other = kFamilyOther; other < kOthers; ++other)
          if (other != kFamilyOther || mxfp4) refuses(library, multiplies, mxfp4, 5, Other(other));
  for (const uint32_t side : {1u, 2u})
    for (const bool mxfp4 : {false, true})
      for (const bool fenced : {false, true}) {
        side_now = side, mxfp4_now = mxfp4, fence = fenced;
        const bool stopped = kChecked && !fenced;
        expect(std::string(kSide[side]) + ": store, " + kFamily[mxfp4] + (fenced ? ", __syncwarp, read" : ", read"), "ascending",
               [] {
                 emu::run_grid(1, 32, kBytes, store_multiply_read);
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
