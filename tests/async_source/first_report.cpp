// SPDX-License-Identifier: Apache-2.0
// Two lanes each copy bytes that another lane wrote before, with no barrier between. The block barrier can report either race. It
// reports the lane that is first in the race check's list, and that depends on when a lane that has waited leaves the list: at the
// next store to global memory. A faster check must keep that. Synthetic CPU test: no device ordering, race or timing claim.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "api.h"
#include "cuda_builtins.h"
#include "shared_races.h"

namespace {
constexpr unsigned kLanes = 96, kShared = 64;
alignas(16) uint8_t memory[128];
alignas(128) thread_local uint8_t shared_slots[kShared + 4096];

void store(unsigned at) { *(volatile uint8_t*)(memory + at) = 1; }
void copy(unsigned slot, unsigned at) {
  emu::copy_async(shared_slots + 16 * slot, memory + at, 16);
  emu::copies_commit();
}
void kernel() {
  switch (threadIdx.x) {  // the warps run in this order
    case 0:
      store(16);
      store(32);
      copy(0, 48);
      emu::copies_wait<0>();  // still in the list
      break;
    case 32:
      copy(1, 16);
      store(64);  // now lane 0 leaves the list, and lane 32 is first
      break;
    case 64: copy(2, 32); break;
  }
  __syncthreads();
  emu::copies_wait<0>();
}
}  // namespace

int main() {
  int out[2];
  if (pipe(out)) return perror("pipe"), 2;
  const pid_t child = fork();
  if (child < 0) return perror("fork"), 2;
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0);
    dup2(out[1], 2);
    setenv("CUDA_EMU_WARP_ORDER", "ascending", 1);
    emu::require_build();
    emu::shared_region(shared_slots, sizeof shared_slots);
    emu::register_global_memory(memory, sizeof memory);
    emu::run_grid({1, 1, 1}, {kLanes, 1, 1}, kShared, kernel);
    _exit(0);
  }
  close(out[1]);
  char said[1024] = "";
  size_t used = 0;
  for (ssize_t n; used < sizeof said - 1 && (n = read(out[0], said + used, sizeof said - 1 - used)) > 0;) used += size_t(n);
  int status = 0;
  waitpid(child, &status, 0);
  const bool ok = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && strstr(said, "global memory at byte 16: no barrier orders this cp.async and the write") &&
                  strstr(said, "by thread 0 (block 0.0.0)") && strstr(said, "(block 0.0.0, thread 32, warp 1, lane 0)");
  printf("%s: %s", ok ? "PASS" : "FAIL", *said ? said : "no report\n");
  return !ok;
}
