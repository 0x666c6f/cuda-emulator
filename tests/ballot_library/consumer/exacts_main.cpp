// SPDX-License-Identifier: Apache-2.0
// The integer products and those of mma_exact.h, of the program and of its shared library. The lanes of a warp meet at the same product of both sides, get the
// exact words, and never meet at two different instructions. Every run is a process of its own, and its whole output and its exit code or signal are compared.
// Synthetic CPU test: no claim about a device.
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
#include "exacts.h"
#include "operations.h"
#include "products.h"

namespace {
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
#else
constexpr bool kChecked = false;
#endif
constexpr uint32_t kFull = 0xFFFFFFFF, kBlocks = 2, kWidth = 64, kBytes = 256, kSides = 5;
alignas(128) uint8_t region[kBytes + 4096];
#define T threadIdx.x
volatile uint32_t* const s = (volatile uint32_t*)region;
const char* const kName[kExacts] = {"s8 with s8", "u8 with s8", "u4 with s4", "exact FP16", "exact BF16", "exact BF16 with C"};
const char* const kNoLane[kExacts] = {"mma_s8 outside a running fiber", "mma_u8s8 outside a running fiber", "mma_u4s4 outside a running fiber",
                                      "a warp instruction outside a running lane", "a warp instruction outside a running lane", "a warp instruction outside a running lane"};
const uint32_t kOfLibrary[kSides] = {0, 0xFFFFFFFF, 0xAAAAAAAA, 0x00000020, 0xFFFF0000};  // the lanes that call the library's
bool of_library(uint32_t side) { return (kOfLibrary[side] >> (T % 32)) & 1; }

/* ---- the words: elements of A and B by row, column and k, so that a dense product tells each D ---- */

struct Kind {
  uint32_t bits;
  int a_low, a_count, b_low, b_count;
};
const Kind kKind[kExacts] = {{8, -128, 256, -128, 256}, {8, 0, 256, -128, 256}, {4, 0, 16, -8, 16}, {16, -7, 15, -7, 15}, {16, -7, 15, -7, 15}, {16, -7, 15, -7, 15}};
struct Place {
  uint32_t block, warp, op, side;
};
int mixed(const Place& p, uint32_t seed, uint32_t i, uint32_t k, int low, int count) {
  return low + int((seed * i + 37 * k + 5 * i * k + 3 * p.block + 7 * p.warp + 13 * p.side) % uint32_t(count));
}
int a_of(const Place& p, uint32_t row, uint32_t k) { return mixed(p, 17, row, k, kKind[p.op].a_low, kKind[p.op].a_count); }
int b_of(const Place& p, uint32_t column, uint32_t k) { return mixed(p, 23, column + 16, k, kKind[p.op].b_low, kKind[p.op].b_count); }
int c_of(uint32_t row, uint32_t column) { return int(row * 8 + column) - 50; }
uint32_t element(uint32_t op, int v) {
  if (op < kExactFp16) return uint32_t(v) & ((1u << kKind[op].bits) - 1);
  const float f = float(v);
  uint32_t u;
  memcpy(&u, &f, 4);
  if (op != kExactFp16) return u >> 16;
  return v ? (u >> 16 & 0x8000) | ((u >> 23 & 255) - 112) << 10 | (u >> 13 & 1023) : 0;
}
uint32_t number(uint32_t op, int v) {
  if (op < kExactFp16) return uint32_t(v);
  const float f = float(v);
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
uint32_t got[kBlocks][kExacts][kSides][kWidth][4];
void products() {
  const uint32_t t = T, g = t % 32 / 4, q = t % 4;  // the thread q of quad g
  for (uint32_t op = 0; op < kExacts; ++op)
    for (uint32_t side = 0; side < kSides; ++side) {
      const Place p{blockIdx.x, t / 32, op, side};
      const uint32_t bits = kKind[op].bits, each = 32 / bits;
      uint32_t a[4] = {}, b[2] = {}, c[4];
      for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t i = 0; i < each; ++i) {
          const uint32_t k = 4 * each * (r / 2) + each * q + i;
          a[r] |= element(op, a_of(p, g + 8 * (r % 2), k)) << (bits * i);
          if (r % 2 == 0) b[r / 2] |= element(op, b_of(p, g, k)) << (bits * i);
        }
        c[r] = number(op, c_of(g + 8 * (r / 2), 2 * q + r % 2));
      }
      (of_library(side) ? library_exact : program_exact)(Exact(op), got[blockIdx.x][op][side][t], a, b, c);
    }
}
void judge() {
  emu::run_grid(kBlocks, kWidth, kBytes, products);
  uint32_t words = 0, unlike = 0;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t op = 0; op < kExacts; ++op)
      for (uint32_t side = 0; side < kSides; ++side)
        for (uint32_t t = 0; t < kWidth; ++t)
          for (uint32_t r = 0; r < 4; ++r) {
            const Place p{b, t / 32, op, side};
            const uint32_t row = t % 32 / 4 + 8 * (r / 2), column = 2 * (t % 4) + r % 2;
            int sum = op == kExactBf16 ? 0 : c_of(row, column);
            for (uint32_t k = 0; k < 256 / kKind[op].bits; ++k) sum += a_of(p, row, k) * b_of(p, column, k);
            ++words, unlike += got[b][op][side][t][r] != number(op, sum);
          }
  fprintf(stderr, "%u words, %u unlike\n", words, unlike);
}

/* ---- a warp at a product and at another instruction ---- */

void zeros(bool library, uint32_t op) {
  const uint32_t a[4] = {}, b[2] = {}, c[4] = {};
  uint32_t d[4];
  (library ? library_exact : program_exact)(Exact(op), d, a, b, c);
}
constexpr uint32_t kLane = 37, kFp16 = kExacts, kVote = kExacts + 1, kOthers = kExacts + 2;  // lane 5 of the second warp
bool lane_in_library;
uint32_t op_now, other_now, side_now, read_back;
void two_instructions() {
  const bool mine = T == kLane, library = mine == lane_in_library;
  if (mine) return zeros(library, op_now);
  if (other_now < kExacts) return zeros(library, other_now);
  if (other_now == kVote) return (void)(library ? library_operation(kBallot, kInt, kFull, 1, 1) : program_operation(kBallot, kInt, kFull, 1, 1));
  const uint32_t a[4] = {}, b[2] = {};
  float c[4] = {};
  library ? library_fp16(c, a, b) : program_fp16(c, a, b);
}

/* ---- a product orders no memory ---- */

bool fence;
void store_multiply_read() {
  if (T == 3) s[21] = 7;
  zeros(of_library(2), op_now);
  if (fence) __syncwarp();
  if (T == 5) read_back = s[21];
}

/* ---- where no lane runs, with a null pointer for each operand ---- */

void nothing() { (side_now ? library_exact : program_exact)(Exact(op_now), nullptr, nullptr, nullptr, nullptr); }
void callback(emu::Lane* const[32]) { nothing(); }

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
void stops(const std::string& name, const std::function<void()>& body, const std::string& says) { expect(name, "ascending", body, "cuda_emu: " + says + "\n", -SIGABRT); }
}  // namespace

int main() {
  emu::require_build();
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"}) expect("words", order, judge, "15360 words, 0 unlike\n", 0);
  for (op_now = 0; op_now < kExacts; ++op_now) {
    const std::string name = kName[op_now];
    for (const bool library : {false, true}) {
      lane_in_library = library, side_now = library;
      const std::string side = library ? "the library's " : "the program's ";
      for (other_now = 0; other_now < kOthers; ++other_now) {
        if (other_now == op_now) continue;
        stops("one lane at " + side + name + ", the others at " + (other_now < kExacts ? kName[other_now] : other_now == kFp16 ? "FP16" : "the ballot"),
              [] { emu::run_grid(1, 64, kBytes, two_instructions); }, "the lanes of a warp are at different instructions (block 0.0.0, thread 37, warp 1, lane 5)");
      }
      stops(side + name + " on the host", nothing, std::string(kNoLane[op_now]) + " (block 0.0.0, thread 0, warp 0, lane 0)");
      stops(side + name + " in a callback", [] { emu::run_grid(1, 32, kBytes, [] { emu::warp_op(callback, nullptr, 0); }); },
            std::string(kNoLane[op_now]) + " (block 0.0.0, thread 31, warp 0, lane 31)");
    }
    for (const bool fenced : {false, true}) {
      fence = fenced;
      const bool stopped = kChecked && !fenced;
      expect("store, " + name + (fenced ? ", __syncwarp, read" : ", read"), "ascending",
             [] {
               emu::run_grid(1, 32, kBytes, store_multiply_read);
               fprintf(stderr, "read %u\n", read_back);
             },
             stopped ? "cuda_emu: a data race in shared memory at byte 84: no barrier orders this read and the write by thread 3 (block 0.0.0) "
                       "(block 0.0.0, thread 5, warp 0, lane 5)\n"
                     : "read 7\n",
             stopped ? -SIGABRT : 0);
    }
  }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
