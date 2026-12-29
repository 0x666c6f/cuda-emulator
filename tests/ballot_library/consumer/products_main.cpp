// SPDX-License-Identifier: Apache-2.0
// emu::mma_fp16 and emu::mma_gb10::bf16 of the program and of its shared library. The lanes of a warp meet at the same product of both sides, get the exact words,
// and never meet at two different instructions. Every fragment is a finite number and every lane takes part. Every run is a process of its own, and its whole
// output and its exit code or signal are compared. Synthetic CPU test: no claim about a device.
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

namespace {
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
#else
constexpr bool kChecked = false;
#endif
constexpr uint32_t kFull = 0xFFFFFFFF, kBlocks = 2, kWidth = 64, kBytes = 16 * kWidth, kSides = 5, kProducts = 2, kSums = 2;
alignas(128) uint8_t region[kBytes + 4096];
#define T threadIdx.x
volatile uint32_t* const s = (volatile uint32_t*)region;
const char* const kProduct[kProducts] = {"FP16", "BF16"};

const uint32_t kOfLibrary[kSides] = {0, 0xFFFFFFFF, 0xAAAAAAAA, 0x00000020, 0xFFFF0000};  // the lanes that call the library's
const char* const kSide[kSides] = {"all in the program", "all in the library", "odd lanes in the library", "lane 5 in the library", "the upper half in the library"};
bool of_library(uint32_t side) { return (kOfLibrary[side] >> (T % 32)) & 1; }
void multiply(bool library, uint32_t bf16, float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  if (bf16) library ? library_bf16(c, a, b) : program_bf16(c, a, b);
  else library ? library_fp16(c, a, b) : program_fp16(c, a, b);
}

/* ---- the words: every factor is a number of halves from -15 to 15, so a product is a number of quarters ---- */

struct Place {
  uint32_t block, warp, bf16, side, sum;
};
int halves(const Place& p, uint32_t seed, uint32_t i, uint32_t k) { return int((seed * i + 11 * k + 5 * i * k + 3 * p.block + 7 * p.warp + 13 * p.side + p.sum) % 31) - 15; }
int a_of(const Place& p, uint32_t row, uint32_t k) { return halves(p, 17, row, k); }
int b_of(const Place& p, uint32_t column, uint32_t k) { return halves(p, 23, column + 16, k); }
// The first sum has a C beside which nothing is lost. The second has 2^25: an addend then has no bits below 1.
int c_of(const Place& p, uint32_t row, uint32_t column) { return p.sum ? 1 << 25 : int(row * 8 + column) - 50; }
uint32_t code(uint32_t bf16, int halves) {
  const float v = float(halves) / 2;
  uint32_t u;
  memcpy(&u, &v, 4);
  if (bf16) return u >> 16;
  return halves ? (u >> 16 & 0x8000) | ((u >> 23 & 255) - 112) << 10 | (u >> 13 & 1023) : 0;
}
// D by whole numbers: each product is cut off toward zero to a whole number beside 2^25, and the sum to the 24 bits of an FP32.
float expected(const Place& p, uint32_t row, uint32_t column) {
  int sum = p.sum ? c_of(p, row, column) : 4 * c_of(p, row, column);
  for (uint32_t k = 0; k < 16; ++k) {
    const int quarters = a_of(p, row, k) * b_of(p, column, k);
    sum += p.sum ? quarters / 4 : quarters;
  }
  if (!p.sum) return float(sum) / 4;
  return float(sum >= 1 << 25 ? sum / 4 * 4 : sum / 2 * 2);
}
float got[kBlocks][kProducts][kSides][kSums][kWidth][4];
void products() {
  const uint32_t t = T, g = t % 32 / 4, q = t % 4;  // the thread q of quad g
  for (uint32_t bf16 = 0; bf16 < kProducts; ++bf16)
    for (uint32_t side = 0; side < kSides; ++side)
      for (uint32_t sum = 0; sum < kSums; ++sum) {
        const Place p{blockIdx.x, t / 32, bf16, side, sum};
        float c[4];
        uint32_t a[4], b[2];
        for (uint32_t r = 0; r < 4; ++r) {
          const uint32_t row = g + 8 * (r % 2), k = 8 * (r / 2) + 2 * q;
          a[r] = code(bf16, a_of(p, row, k)) | code(bf16, a_of(p, row, k + 1)) << 16;
          c[r] = float(c_of(p, g + 8 * (r / 2), 2 * q + r % 2));
        }
        for (uint32_t r = 0; r < 2; ++r) b[r] = code(bf16, b_of(p, g, 8 * r + 2 * q)) | code(bf16, b_of(p, g, 8 * r + 2 * q + 1)) << 16;
        multiply(of_library(side), bf16, c, a, b);
        memcpy(got[blockIdx.x][bf16][side][sum][t], c, 16);
      }
}
void judge() {
  emu::run_grid(kBlocks, kWidth, kBytes, products);
  uint32_t words = 0, unlike = 0;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t bf16 = 0; bf16 < kProducts; ++bf16)
      for (uint32_t side = 0; side < kSides; ++side)
        for (uint32_t sum = 0; sum < kSums; ++sum)
          for (uint32_t t = 0; t < kWidth; ++t)
            for (uint32_t r = 0; r < 4; ++r) {
              const float want = expected({b, t / 32, bf16, side, sum}, t % 32 / 4 + 8 * (r / 2), 2 * (t % 4) + r % 2);
              ++words, unlike += memcmp(&got[b][bf16][side][sum][t][r], &want, 4) != 0;
            }
  fprintf(stderr, "%u words, %u unlike\n", words, unlike);
}

/* ---- a warp at a product and at another instruction ---- */

void ones(bool library, uint32_t bf16) {
  const uint32_t one = code(bf16, 2) * 0x10001u, a[4] = {one, one, one, one}, b[2] = {one, one};
  float c[4] = {1, 1, 1, 1};
  multiply(library, bf16, c, a, b);
}
constexpr uint32_t kLane = 37, kRows = kOps, kOther = kOps + 1, kOthers = kOps + 2;  // lane 5 of the second warp; behind the votes and shuffles, the row load and the other product
bool lane_in_library, lane_multiplies;
uint32_t bf16_now, other_now;
void two_operations() {
  for (uint32_t i = 0; i < 4; ++i) s[4 * T + i] = i;
  __syncthreads();
  const bool mine = T == kLane, library = mine == lane_in_library;
  uint32_t r[4];
  if (mine == lane_multiplies) ones(library, bf16_now);
  else if (other_now == kOther) ones(library, 1 - bf16_now);
  else if (other_now == kRows) library ? library_rows(r, s + 4 * T) : program_rows(r, s + 4 * T);
  else (void)(library ? library_operation(Op(other_now), kInt, kFull, 1, 1) : program_operation(Op(other_now), kInt, kFull, 1, 1));
}

/* ---- a product orders no memory ---- */

uint32_t side_now, read_back;
bool fence;
void store_multiply_read() {
  if (T == 3) s[21] = 7;
  ones(of_library(side_now), bf16_now);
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
  for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:17"}) expect("words", order, judge, "10240 words, 0 unlike\n", 0);
  const char* const names[kOthers] = {"any", "all", "xor", "up", "index", "down", "ballot", "the row load", "the other product"};
  for (const bool library : {false, true})
    for (const bool multiplies : {false, true})
      for (uint32_t bf16 = 0; bf16 < kProducts; ++bf16)
        for (uint32_t other = 0; other < kOthers; ++other) {
          if (other == kOther && multiplies) continue;  // the pair is there with the products the other way round
          lane_in_library = library, lane_multiplies = multiplies, bf16_now = bf16, other_now = other;
          stops(std::string("one lane in the ") + (library ? "library" : "program") + " at " + (multiplies ? kProduct[bf16] : names[other]) + ", the others at " +
                    (multiplies ? names[other] : kProduct[bf16]),
                [] { emu::run_grid(1, 64, kBytes, two_operations); }, "the lanes of a warp are at different instructions (block 0.0.0, thread 37, warp 1, lane 5)\n");
        }
  for (uint32_t side = 0; side < kSides; ++side)
    for (uint32_t bf16 = 0; bf16 < kProducts; ++bf16)
      for (const bool fenced : {false, true}) {
        side_now = side, bf16_now = bf16, fence = fenced;
        const bool stopped = kChecked && !fenced;
        expect(std::string(kSide[side]) + ": store, " + kProduct[bf16] + (fenced ? ", __syncwarp, read" : ", read"), "ascending",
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
