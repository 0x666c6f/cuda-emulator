// SPDX-License-Identifier: Apache-2.0
// emu::last_warp_sync_site() and _mask(): the __syncwarp that each lane passed last, and its mask, as an object of the source, the same at every optimization level.
// Built three ways (warp_sync_site_O0, _Os, _O3_noinline), as -Os and -O3 -fno-inline merge or split the code of the branches below
// (tests/libcudacxx lane_mask, #1326). Synthetic CPU test: no claim about a device's order or time; sites are only compared with each other.
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "cuda_builtins.h"

namespace {
constexpr uint32_t kBlocks = 2, kThreads = 64, kShared = 128;
alignas(128) uint8_t region[kShared + 4096];
#define T threadIdx.x

enum Step { start, full, branch, branch_peer, tail, loop1, loop2, kSteps };
const void* seen[kBlocks][kThreads][kSteps];
uint32_t masks[kBlocks][kThreads][kSteps];

// The same last statement in both branches, which a compiler may merge into one call: the site must still be that of the branch.
__attribute__((noinline)) const void* look() { return emu::last_warp_sync_site(); }

void kernel() {
  const uint32_t b = blockIdx.x, t = T, lane = t % 32;
  const void** s = seen[b][t];
  uint32_t* m = masks[b][t];
  s[start] = emu::last_warp_sync_site();
  m[start] = emu::last_warp_sync_mask();
  __syncwarp();
  s[full] = emu::last_warp_sync_site();
  m[full] = emu::last_warp_sync_mask();
  if (lane % 2 == 0) {
    __syncwarp(0x55555555u);
    s[branch] = emu::last_warp_sync_site();
    m[branch] = emu::last_warp_sync_mask();
    m[branch_peer] = emu::last_warp_sync_mask(lane ^ 2u);
    s[branch_peer] = emu::last_warp_sync_site(lane ^ 2u);  // a lane of the same group, which went on with it
    s[tail] = look();
  } else {
    __syncwarp(0xAAAAAAAAu);
    s[branch] = emu::last_warp_sync_site();
    m[branch] = emu::last_warp_sync_mask();
    m[branch_peer] = emu::last_warp_sync_mask(lane ^ 2u);
    s[branch_peer] = emu::last_warp_sync_site(lane ^ 2u);
    s[tail] = look();
  }
  for (int i = 0; i < 2; ++i) {
    __syncwarp();
    s[i ? loop2 : loop1] = emu::last_warp_sync_site();
    m[i ? loop2 : loop1] = emu::last_warp_sync_mask();
  }
}

uint32_t wrong = 0, checks = 0;
void want(bool ok, const char* what, uint32_t b, uint32_t t) {
  ++checks;
  if (!ok && !wrong++) fprintf(stderr, "block %u thread %u: %s\n", b, t, what);
}

// A use that must stop: in a child process, which must not end with 0.
bool stops(void (*body)()) {
  fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) return false;
  if (!pid) {
    if (!freopen("/dev/null", "w", stderr)) _exit(3);
    body();
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return false;
  return !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
void outside_a_lane() { (void)emu::last_warp_sync_site(); }
void lane_32() { emu::run_grid(1, 32, kShared, [] { (void)emu::last_warp_sync_site(32); }); }
void lane_the_warp_lacks() { emu::run_grid(1, 40, kShared, [] { if (T == 32) (void)emu::last_warp_sync_site(9); }); }
void mask_outside_a_lane() { (void)emu::last_warp_sync_mask(); }
void mask_lane_32() { emu::run_grid(1, 32, kShared, [] { (void)emu::last_warp_sync_mask(32); }); }
void short_warp_ok() {  // the 8 lanes of a last warp of 8 each have their own
  emu::run_grid(1, 40, kShared, [] {
    if (T < 32) return;
    __syncwarp(0xFFu);
    if (!emu::last_warp_sync_site(T % 32) || emu::last_warp_sync_site((T + 1) % 8) != emu::last_warp_sync_site() || emu::last_warp_sync_mask() != 0xFFu) abort();
  });
}
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  emu::run_grid(kBlocks, kThreads, kShared, kernel);
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t t = 0; t < kThreads; ++t) {
      const void* const* s = seen[b][t];
      const void* const* other = seen[b][t ^ 1];  // the other branch
      const void* const* first = seen[0][t % 32 + 32 * (t / 32)];
      want(!s[start], "a site before any __syncwarp of the block", b, t);
      want(s[full] && s[full] == seen[b][0][full], "the full __syncwarp is not one site for all lanes", b, t);
      want(s[branch] && s[branch] != s[full], "the branch has the site of the earlier __syncwarp", b, t);
      want(s[branch] != other[branch], "the two branches have one site", b, t);
      want(s[branch_peer] == s[branch], "a lane of the same group has another site", b, t);
      want(s[tail] == s[branch], "the shared tail of the branches does not see the site of its branch", b, t);
      want(s[branch] == seen[b][t % 2][branch], "lanes of one branch have different sites", b, t);
      want(s[loop1] && s[loop1] == s[loop2] && s[loop1] != s[branch] && s[loop1] != s[full], "the __syncwarp of the loop", b, t);
      want(s[full] == first[full] && s[branch] == first[branch] && s[loop1] == first[loop1], "a site differs between blocks", b, t);
      const uint32_t* m = masks[b][t];
      const uint32_t own = t % 2 ? 0xAAAAAAAAu : 0x55555555u;
      want(m[start] == 0 && m[full] == 0xFFFFFFFFu && m[loop1] == 0xFFFFFFFFu && m[loop2] == 0xFFFFFFFFu, "the mask of a full __syncwarp, or 0 before any", b, t);
      want(m[branch] == own && m[branch_peer] == own, "the mask of the branch", b, t);
    }
  const bool stop1 = stops(outside_a_lane), stop2 = stops(lane_32), stop3 = stops(lane_the_warp_lacks), ok4 = !stops(short_warp_ok);
  const bool stop5 = stops(mask_outside_a_lane), stop6 = stops(mask_lane_32);
  want(stop1, "a call outside a running lane does not stop", 0, 0);
  want(stop2, "lane 32 does not stop", 0, 0);
  want(stop3, "a lane that the short last warp lacks does not stop", 0, 0);
  want(ok4, "the lanes of a short last warp", 0, 0);
  want(stop5 && stop6, "a wrong use of last_warp_sync_mask does not stop", 0, 0);
  printf("warp_sync_site: %u checks over %u blocks of %u threads, 5 wrong uses stop, %u wrong\n", checks, kBlocks, kThreads, wrong);
  return wrong ? 1 : 0;
}
