// SPDX-License-Identifier: Apache-2.0
// emu::ldmatrix_x4 of the program and of its shared library. The lanes of a warp meet at it in every mix, get the words of the right rows, and the race check
// sees each row as a load by the lane that gives it. All rows are in shared memory, aligned, and written before. Every run is a process of its own, and its
// whole output and its exit code or signal are compared. Synthetic CPU test: no claim about a device.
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
#include "rows.h"

namespace {
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
#else
constexpr bool kChecked = false;
#endif
constexpr uint32_t kFull = 0xFFFFFFFF, kBlocks = 2, kWidth = 64, kBytes = 16 * kWidth, kSides = 5, kMaps = 4;
alignas(128) uint8_t region[kBytes + 4096];
#define T threadIdx.x
volatile uint32_t* const s = (volatile uint32_t*)region;

const uint32_t kOfLibrary[kSides] = {0, 0xFFFFFFFF, 0xAAAAAAAA, 0x00000020, 0xFFFF0000};  // the lanes that call the library's
const char* const kSide[kSides] = {"all in the program", "all in the library", "odd lanes in the library", "lane 5 in the library", "the upper half in the library"};
void rows(uint32_t side, uint32_t (&r)[4], const volatile uint32_t* row) {
  if ((kOfLibrary[side] >> (T % 32)) & 1) library_rows(r, row);
  else program_rows(r, row);
}
uint32_t value(uint32_t b, uint32_t warp, uint32_t row, uint32_t word) { return 0x51000000u + 0x100000u * b + 0x10000u * warp + 0x100u * row + word; }
// Each lane writes a row of its own warp.
void fill() {
  for (uint32_t i = 0; i < 4; ++i) s[4 * T + i] = value(blockIdx.x, T / 32, T % 32, i);
  __syncthreads();
}

/* ---- the words ---- */

// Which row a lane gives: its own, a permutation, one for all, and one for two lanes.
uint32_t given(uint32_t map, uint32_t lane) { return map == 0 ? lane : map == 1 ? (5 * lane + 3) % 32 : map == 2 ? 9 : 31 - lane / 2; }
uint32_t got[kBlocks][kSides][kMaps][kWidth][4];
void loads() {
  fill();
  for (uint32_t side = 0; side < kSides; ++side)
    for (uint32_t map = 0; map < kMaps; ++map) {
      uint32_t r[4];
      rows(side, r, s + 4 * (T / 32 * 32 + given(map, T % 32)));
      for (uint32_t i = 0; i < 4; ++i) got[blockIdx.x][side][map][T][i] = r[i];
    }
}
void judge() {
  emu::run_grid(kBlocks, kWidth, kBytes, loads);
  uint32_t words = 0, unlike = 0;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t side = 0; side < kSides; ++side)
      for (uint32_t map = 0; map < kMaps; ++map)
        for (uint32_t t = 0; t < kWidth; ++t)
          for (uint32_t i = 0; i < 4; ++i)  // word i is of matrix i: lanes 8i to 8i + 7 give its rows, and four lanes share one
            ++words, unlike += got[b][side][map][t][i] != value(b, t / 32, given(map, 8 * i + t % 32 / 4), t % 4);
  fprintf(stderr, "%u words, %u unlike\n", words, unlike);
}

/* ---- a store by lane 3 into its row, which lane 5 gives too ---- */

enum Order { kStoreLoad, kLibraryStoreLoad, kLoadStore, kFenced, kOwnRows, kOrders };
const char* const kOrder[kOrders] = {"store, rows", "store in the library, rows", "rows, store", "store, __syncwarp, rows", "each stores into its own row, rows"};
constexpr uint32_t kWriter = 3, kReader = 5, kWord = 2, kNew = 0x7E570000;
uint32_t side_now, words_now[32][4];
Order order_now;
void one_store() {
  fill();
  const uint32_t t = T, row = t == kReader && order_now != kOwnRows ? kWriter : t;
  volatile uint32_t* const to = s + 4 * t + kWord;
  if (t == kWriter && (order_now == kStoreLoad || order_now == kFenced)) program_store(to, kNew + t);
  if (t == kWriter && order_now == kLibraryStoreLoad) library_store(to, kNew + t);
  if (order_now == kOwnRows) program_store(to, kNew + t);
  if (order_now == kFenced) __syncwarp();
  rows(side_now, words_now[t], s + 4 * row);
  if (t == kWriter && order_now == kLoadStore) program_store(to, kNew + t);
}
void judge_store() {
  emu::run_grid(1, 32, kBytes, one_store);
  uint32_t unlike = 0;
  for (uint32_t t = 0; t < 32; ++t)
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t lane = 8 * i + t / 4, row = lane == kReader && order_now != kOwnRows ? kWriter : lane, word = t % 4;
      const bool is_new = word == kWord && (order_now == kOwnRows || (row == kWriter && order_now != kLoadStore));
      unlike += words_now[t][i] != (is_new ? kNew + row : value(0, 0, row, word));
    }
  fprintf(stderr, "128 words, %u unlike\n", unlike);
}

/* ---- a warp at the row load and at another instruction ---- */

constexpr uint32_t kLane = 37;  // lane 5 of the second warp
bool lane_in_library, lane_loads;
Op op_now;
void two_operations() {
  fill();
  const bool mine = T == kLane, library = mine == lane_in_library;
  uint32_t r[4];
  if (mine == lane_loads) library ? library_rows(r, s + 4 * T) : program_rows(r, s + 4 * T);
  else (void)(library ? library_operation(op_now, kInt, kFull, 1, 1) : program_operation(op_now, kInt, kFull, 1, 1));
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
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"}) expect("words", order, judge, "10240 words, 0 unlike\n", 0);
  for (uint32_t side = 0; side < kSides; ++side)
    for (int order = 0; order < kOrders; ++order) {
      side_now = side, order_now = Order(order);
      const std::string name = std::string(kSide[side]) + ": " + kOrder[order], race = "a data race in shared memory at byte 56: no barrier orders this ";
      if (!kChecked || order >= kFenced) expect(name, "ascending", judge_store, "128 words, 0 unlike\n", 0);
      else if (order == kLoadStore) stops(name, judge_store, race + "write and the ldmatrix by thread 5 (block 0.0.0) (block 0.0.0, thread 3, warp 0, lane 3)\n");
      else stops(name, judge_store, race + "ldmatrix and the write by thread 3 (block 0.0.0) (block 0.0.0, thread 5, warp 0, lane 5)\n");
    }
  const char* const names[kOps] = {"any", "all", "xor", "up", "index", "down", "ballot"};
  for (const bool library : {false, true})
    for (const bool loads : {false, true})
      for (int op = 0; op < kOps; ++op) {
        lane_in_library = library, lane_loads = loads, op_now = Op(op);
        stops(std::string("one lane in the ") + (library ? "library" : "program") + " at " + (loads ? "the rows" : names[op]) + ", the others at " + (loads ? names[op] : "the rows"),
              [] { emu::run_grid(1, 64, kBytes, two_operations); },
              "the lanes of a warp are at different instructions (block 0.0.0, thread 37, warp 1, lane 5)\n");
      }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
