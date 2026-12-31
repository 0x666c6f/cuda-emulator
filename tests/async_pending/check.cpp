// SPDX-License-Identifier: Apache-2.0
// Reads of a cp.async's destination before its wait, with barriers on both sides, so that they race with nothing. Each kernel uses
// row 5 of shared memory, bytes 80 to 95, and runs in a process of its own. Without the race check all kernels run to the end and find
// the declared bytes. With it, those that read a copy in flight must stop with the declared message, and the others run as before.
// Synthetic CPU test: no device ordering, race or timing claim.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#define CUDA_EMU_ATOMIC_ADD_U32
#include "api.h"
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
constexpr bool kChecked = true;
#else
constexpr bool kChecked = false;
#endif

namespace {
constexpr uint32_t kSmem = 512;
constexpr uint32_t U = 0xCDCDCDCD, P = 0xA5A5A5A5, D = 0xDEADBEEF;  // the emulator's bytes: never written, in flight; and never read
alignas(128) uint8_t region[kSmem + 4096];
uint8_t* const row = region + 80;
alignas(16) const uint32_t kNew[4] = {0x11111111, 0x22222222, 0x33333333, 0x44444444};
alignas(16) const uint32_t kNext[4] = {0x55555555, 0x66666666, 0x77777777, 0x88888888};
uint32_t seen[32][4];  // by row, what was read last
volatile uint32_t twelve = 12, sink;

// One group with bytes [at, at + n) of the row.
void put(const uint32_t* from, uint32_t at, uint32_t n) {
  emu::copy_async(row + at, (const uint8_t*)from + at, n);
  emu::copies_commit();
}
template <class V>
void load(uint32_t at) {
  const V v = *(const volatile V*)(row + at);
  memcpy((uint8_t*)seen[5] + at, &v, sizeof v);
}
void four() { load<uint32_t>(0), load<uint32_t>(4), load<uint32_t>(8), load<uint32_t>(12); }
// Warp 1 loads rows 0 to 31. Lane 5 of it, thread 37, gives the address of row 5.
void rows() {
  const uint32_t lane = threadIdx.x % 32;
  if (threadIdx.x < 32) return;
  uint32_t r[4];
  emu::ldmatrix_x4(r, region + 16 * lane);
  for (uint32_t m = 0; m < 4; m++) seen[8 * m + lane / 4][lane % 4] = r[m];
}
void swap_lanes() { sink = __shfl_xor_sync(0xFFFFFFFFu, threadIdx.x, 1); }

#define T threadIdx.x
#define BLOCK __syncthreads()
#define WAIT emu::copies_wait<0>()
#define SOME __syncwarp(0x260u)  // lanes 5, 6 and 9
#define KERNEL(...) [] { __VA_ARGS__; }
#define EARLY(what, thread) "the " what " by thread " thread " was of the destination of a cp.async in flight, in shared memory at byte "
struct Case {
  const char* name;
  uint32_t want[4];   // row 5 as it was read
  const char* stops;  // the message of the check, without code addresses, or null
  void (*kernel)();
};
const Case kCases[] = {
    {"a row", {P, P, P, P}, EARLY("ldmatrix", "37") "80: 16 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; rows(); BLOCK; if (T == 5) WAIT)},
    {"half of a row", {U, U, P, P}, EARLY("ldmatrix", "37") "88: 8 of its 8 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 8, 8); BLOCK; rows(); BLOCK; if (T == 5) WAIT)},
    {"a word of a row", {U, P, U, U}, EARLY("ldmatrix", "37") "84: 4 of its 4 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 4, 4); BLOCK; rows(); BLOCK; if (T == 5) WAIT)},
    {"a load of a word", {D, D, P, D}, EARLY("read", "40") "88: 4 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 40) load<uint32_t>(8); BLOCK; if (T == 5) WAIT)},
    {"a load of the last byte", {D, D, D, 0xA5ADBEEF},
     EARLY("read", "40") "95: 1 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 40) load<uint8_t>(15); BLOCK; if (T == 5) WAIT)},
    {"memcpy of 12 bytes", {U, U, P, D}, EARLY("read", "40") "88: 4 of its 8 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 8, 8); BLOCK; if (T == 40) memcpy(seen[5], row, twelve); BLOCK; if (T == 5) WAIT)},
    {"an atomic", {D, P, D, D}, EARLY("atomic", "40") "84: 4 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 40) seen[5][1] = atomicAdd((uint32_t*)row + 1, 0u); BLOCK; if (T == 5) WAIT)},
    {"warp barriers", {P, D, D, D}, EARLY("read", "9") "80: 4 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); __syncwarp(); if (T == 9) load<uint32_t>(0); __syncwarp(); if (T == 5) WAIT)},
    {"the lane itself", {P, D, D, D}, EARLY("read", "5") "80: 4 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) { put(kNew, 0, 16); load<uint32_t>(0); WAIT; })},
    {"two lanes read", {P, D, D, D}, EARLY("read", "40") "80: 4 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 40 || T == 41) load<uint32_t>(0); BLOCK; if (T == 5) WAIT)},
    {"the second of two groups", {0x11111111, 0x22222222, P, P},
     EARLY("ldmatrix", "37") "88: 8 of its 8 bytes, group 1 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) { put(kNew, 0, 8); put(kNew, 8, 8); emu::copies_wait<1>(); } BLOCK; rows(); BLOCK; if (T == 5) WAIT)},
    {"copies of two lanes", {P, P, P, P}, EARLY("ldmatrix", "37") "88: 8 of its 8 bytes, group 0 of thread 6 (block 0.0.0, thread 6, warp 0, lane 6)",
     KERNEL(if (T == 5) put(kNew, 0, 8); if (T == 6) put(kNew, 8, 8); BLOCK; rows(); BLOCK; if (T == 6) WAIT; BLOCK; if (T == 5) WAIT)},
    // Lane 5 has two empty groups behind its copy and lane 6 has none, so the same depth ends only the copy of lane 5.
    {"some lanes, one waits too deep", {U, 0x22222222, P, U}, EARLY("read", "9") "88: 4 of its 4 bytes, group 0 of thread 6 (block 0.0.0, thread 6, warp 0, lane 6)",
     KERNEL(if (T == 5) { put(kNew, 4, 4); emu::copies_commit(); emu::copies_commit(); emu::copies_wait<2>(); } if (T == 6) { put(kNew, 8, 4); emu::copies_wait<2>(); }
            if (T == 5 || T == 6 || T == 9) SOME; if (T == 9) four(); if (T == 5 || T == 6 || T == 9) SOME; if (T == 6) WAIT)},
    // The next store to the bytes is not the one of the wait.
    {"the next copy", {P, P, P, P}, EARLY("ldmatrix", "37") "80: 16 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; rows(); BLOCK; if (T == 5) { put(kNext, 0, 16); WAIT; })},
    {"a store of another lane", {P, D, D, D}, EARLY("read", "40") "80: 4 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 33, warp 1, lane 1)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 40) load<uint32_t>(0); BLOCK; if (T == 33) *(volatile uint32_t*)row = 7; BLOCK;
            if (T == 5) WAIT)},
    // That store does not end the copy: its bytes are read, but the wait replaces them later.
    {"read after a store of another lane", {7, D, D, D}, EARLY("read", "40") "80: 4 of its 16 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 33) *(volatile uint32_t*)row = 7; BLOCK; if (T == 40) load<uint32_t>(0); BLOCK;
            if (T == 5) WAIT)},
    // No barrier orders the read and the wait: still the message for a race, also where another read is only too early.
    {"the wait races", {P, D, D, D},
     "a data race in shared memory at byte 80: no barrier orders this write and the read by thread 9 (block 0.0.0) (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 9) load<uint32_t>(0); swap_lanes(); if (T == 5) WAIT)},
    {"the wait races at a later byte", {P, D, D, P},
     "a data race in shared memory at byte 92: no barrier orders this write and the read by thread 9 (block 0.0.0) (block 0.0.0, thread 5, warp 0, lane 5)",
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 40) load<uint32_t>(0); BLOCK; if (T == 9) load<uint32_t>(12); swap_lanes(); if (T == 5) WAIT)},
    // Nothing in flight where the lanes read.
    {"the first of two groups", {0x11111111, 0x22222222, D, D}, nullptr,
     KERNEL(if (T == 5) { put(kNew, 0, 8); put(kNew, 8, 8); emu::copies_wait<1>(); } BLOCK; if (T == 40) load<uint64_t>(0); BLOCK; if (T == 5) WAIT)},
    {"some lanes, each waits at its depth", {U, 0x22222222, 0x33333333, U}, nullptr,
     KERNEL(if (T == 5) { put(kNew, 4, 4); emu::copies_commit(); emu::copies_commit(); emu::copies_wait<2>(); } if (T == 6) { put(kNew, 8, 4); WAIT; }
            if (T == 5 || T == 6 || T == 9) SOME; if (T == 9) four())},
    // The check does not know that the store is lost. Nobody reads before the wait, so nothing is reported.
    {"only a store of another lane", {0x11111111, D, D, D}, nullptr,
     KERNEL(if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 33) *(volatile uint32_t*)row = 7; BLOCK; if (T == 5) WAIT; BLOCK;
            if (T == 40) load<uint32_t>(0))},
    {"on both sides of a copy", {U, D, D, U}, nullptr,
     KERNEL(if (T == 5) put(kNew, 4, 4), put(kNew, 8, 4); BLOCK; if (T == 40) load<uint32_t>(0), load<uint32_t>(12); BLOCK; if (T == 5) WAIT)},
    {"read before the issue", {U, U, U, U}, nullptr, KERNEL(rows(); BLOCK; if (T == 5) put(kNew, 0, 16); BLOCK; if (T == 5) WAIT)},
    {"waited, read, used again", {0x55555555, 0x66666666, 0x77777777, 0x88888888}, nullptr,
     KERNEL(if (T == 5) { put(kNew, 0, 16); WAIT; } BLOCK; rows(); BLOCK; if (T == 5) put(kNext, 0, 16); BLOCK;
            if (T == 5) WAIT; BLOCK; rows())},
};

// Its exit status or signal, and what it says.
int run(const Case& c, uint64_t seed, std::string& said) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends)) abort();
  const pid_t pid = fork();
  if (pid < 0) abort();
  if (pid == 0) {
    dup2(ends[1], STDERR_FILENO);
    prctl(PR_SET_DUMPABLE, 0);  // no crash report for an expected stop
    for (auto& r : seen)
      for (uint32_t& w : r) w = D;
    emu::B.rng = seed;
    emu::run_grid(2, 64, kSmem, c.kernel);
    if (!memcmp(seen[5], c.want, 16)) _exit(0);
    fprintf(stderr, "read %08x %08x %08x %08x\n", seen[5][0], seen[5][1], seen[5][2], seen[5][3]);
    _exit(1);
  }
  close(ends[1]);
  char part[512];
  said.clear();
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) abort();
  for (size_t code; (code = said.find(" (code 0x")) != std::string::npos;) said.erase(code, said.find(')', code) + 1 - code);
  // A race check that also says which store of a race is a cp.async's is right as well.
  const std::string label = "; this write is the destination of a cp.async";
  if (const size_t at = said.find(label); at != std::string::npos) said.erase(at, label.size());
  return WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  unsetenv("CUDA_EMU_BLOCK_ORDER");
  uint32_t stopped = 0, ran = 0, wrong = 0;
  uint64_t seed = 0;
  std::string said;
  for (const Case& c : kCases)
    for (const char* order : {"legacy", "ascending", "descending", "seeded:5", "interleaved:7"}) {
      setenv("CUDA_EMU_WARP_ORDER", order, 1);
      const bool stop = kChecked && c.stops;
      const int rc = run(c, seed += 0x9E3779B97F4A7C15ull, said);
      const std::string want = stop ? std::string("cuda_emu: ") + c.stops + "\n" : "";
      (stop ? stopped : ran)++;
      if (rc == (stop ? -SIGABRT : 0) && said == want) continue;
      fprintf(stderr, "%s, %s: %d\n  got  %s\n  want %s\n", c.name, order, rc, said.c_str(), want.c_str());
      wrong++;
    }
  printf("%u launches stopped, %u ran, %u wrong\n", stopped, ran, wrong);
  return wrong != 0;
}
