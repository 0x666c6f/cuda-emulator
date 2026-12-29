// SPDX-License-Identifier: Apache-2.0
// The size of a launch by emu::run_grid and by cudaLaunchKernelEx: an empty grid, a grid over 2147483647 x 65535 x 65535 and a block over 1024 threads stop
// before the launch is counted, before the race check is told of it and before a thread runs. The largest sizes start. What stopped a launch before keeps
// its words, and a launch inside another one is told first.
//
// No large grid is run through, also not where a check is missing: the body of each of these launches ends the process in its first thread.
//
// The inner launches have no defined end on a tree that lets them pass. tests/launch_inside/source.py tells it from the text, and CTest runs this only behind
// it. Synthetic CPU test: no device or timing claim. Every run is a process of its own, and its whole output and its exit code or signal are compared.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "launch_ex.h"

namespace {
uint32_t starts = 0;
}
namespace emu {
// The core calls it at the start of a launch where a program has it. The race check is not linked here, so this one is counted instead.
void races_launch();
void races_launch() { starts++; }
}  // namespace emu

namespace {
constexpr uint32_t kSeconds = 20, kShared = 128, kMaxX = 0x7FFFFFFF, kMaxYZ = 65535;
alignas(128) uint8_t region[kShared + 4096];
#define T threadIdx.x

const char* const kEmpty = "a launch of an empty grid";
const char* const kGrid = "a larger grid than a device takes";
const char* const kBlock = "a larger block than a device takes";
const char* const kWarps = "blocks are whole warps in x";

enum Route { kDirect, kWrapped };
const char* const kRoutes[] = {"run_grid", "cudaLaunchKernelEx"};
struct Size {
  dim3 grid, block;
  size_t shared;
};
void launch(Route route, const Size& s, void (*kernel)()) {
  const cudaLaunchConfig_t c = {s.grid, s.block, s.shared, nullptr, nullptr, 0};
  if (route == kWrapped) cudaLaunchKernelEx(&c, kernel);
  else emu::run_grid(s.grid, s.block, s.shared, kernel);
}

struct Bad {
  const char* name;
  dim3 grid;
  uint32_t threads;
  const char* says;
};
const Bad kBad[] = {
    {"no blocks in x", dim3(0, 1, 1), 32, kEmpty},           {"no blocks in y", dim3(1, 0, 1), 32, kEmpty},
    {"no blocks in z", dim3(1, 1, 0), 32, kEmpty},           {"2147483648 blocks in x", dim3(kMaxX + 1, 1, 1), 32, kGrid},
    {"65536 blocks in y", dim3(1, 65536, 1), 32, kGrid},     {"65536 blocks in z", dim3(1, 1, 65536), 32, kGrid},
    {"a block of 1056 threads", dim3(1, 1, 1), 1056, kBlock},
};

/* ---- what is told of a run ------------------------------------------------------------------------------------------------------------- */

uint32_t entered = 0;  // threads of the launch that is looked at
void report() {
  fprintf(stderr, "launch %llu, %u threads entered, %u starts\n", (unsigned long long)emu::launch_count(), entered, starts);
}
void at_abort(int) { report(); }
std::string told(uint32_t launches, uint32_t threads, uint32_t started) {
  return "launch " + std::to_string(launches) + ", " + std::to_string(threads) + " threads entered, " + std::to_string(started) + " starts\n";
}
std::string stop_at(const char* says, const char* place = "block 0.0.0, thread 0, warp 0, lane 0") {
  return std::string("cuda_emu: ") + says + " (" + place + ")\n";
}

// The body of every launch that is not to start, or that is too large to run through.
void first_thread() {
  entered++;
  fprintf(stderr, "in block %u.%u.%u of %u.%u.%u with %u threads\n", blockIdx.x, blockIdx.y, blockIdx.z, gridDim.x, gridDim.y, gridDim.z, blockDim.x);
  report();
  _exit(4);  // not exit: a lane runs
}
void at_last(Route route, const Size& s) {
  launch(route, s, first_thread);
  fputs("the launch came back\n", stderr);
  report();
  _exit(3);
}
// A launch that ends, so that there is a count to keep. It leaves another block in B.idx than the 0.0.0 of a refusal.
void one_before() {
  emu::run_grid(dim3(1, 1, 3), 32, 0, [] {});
  starts = 0;
}

/* ---- a body that stops, and a launch from a lane ----------------------------------------------------------------------------------------- */

void body_that_stops() {
  if (blockIdx.x != 1 || T != 5) return;
  entered++;
  emu::no_instruction();
}
Route inner_route;
Size inner_size;
void outer() {
  if (blockIdx.x == 1 && T == 37) at_last(inner_route, inner_size);
}

/* ---- small launches that run to their end -------------------------------------------------------------------------------------------------- */

constexpr uint32_t kX = 3, kY = 2, kZ = 4, kBlocks = kX * kY * kZ;
uint32_t visits[2][kBlocks * 1024 + 1];
std::vector<uint32_t> order[2];
Route now;
void visit() {
  const uint32_t block = (blockIdx.z * kY + blockIdx.y) * kX + blockIdx.x;
  const bool in = blockIdx.x < kX && blockIdx.y < kY && blockIdx.z < kZ && gridDim.x == kX && gridDim.y == kY && gridDim.z == kZ && blockDim.y == 1 && blockDim.z == 1;
  const uint32_t at = in ? block * blockDim.x + T : kBlocks * 1024;
  __syncthreads();
  visits[now][at] += 0x100000 + 0x10 * at + blockDim.x / 32 % 16;  // a second visit shows
  if (T == 0) order[now].push_back(block);
}
void by_both_routes(uint32_t threads) {
  uint32_t words = 0, unlike = 0;
  const auto same = [&](uint64_t is, uint64_t want) { words++, unlike += is != want; };
  for (const Route route : {kDirect, kWrapped}) {
    now = route;
    launch(route, {dim3(kX, kY, kZ), threads, kShared}, visit);
    same(emu::launch_count(), 2u + route);
    same(starts, 1u + route);
    for (uint32_t i = 0; i < kBlocks * 1024 + 1; i++) same(visits[route][i], i < kBlocks * threads ? 0x100000 + 0x10 * i + threads / 32 % 16 : 0);
    uint32_t seen = 0;
    for (const uint32_t block : order[route]) seen |= 1u << (block % 32);
    same(seen, (1u << kBlocks) - 1);
    same(order[route].size(), kBlocks);
  }
  same(order[kDirect] == order[kWrapped], true);
  fprintf(stderr, "%u words, %u unlike\n", words, unlike);
}

/* ---- one process for each ------------------------------------------------------------------------------------------------------------------ */

uint32_t cases = 0, wrong = 0;
constexpr const char* kBlockOrder = "CUDA_EMU_BLOCK_ORDER";
constexpr const char* kWarpOrder = "CUDA_EMU_WARP_ORDER";
struct Set {
  const char *name, *value;
};
// An end is an exit code, or a signal as a negative number.
void expect(const std::string& name, const Set& set, const std::function<void()>& body, const std::string& want, int want_end) {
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
    unsetenv(kBlockOrder);
    unsetenv(kWarpOrder);
    one_before();
    setenv(set.name, set.value, 1);
    signal(SIGABRT, at_abort);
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
  fprintf(stderr, "%s, %s=%s: ends with %d, not %d\n got  %s\n want %s\n", name.c_str(), set.name, set.value, end, want_end, said.c_str(), want.c_str());
}
void refused(const std::string& name, Route route, const Set& set, const Size& s, const char* says) {
  expect(name + " by " + kRoutes[route], set, [=] { at_last(route, s); }, stop_at(says) + told(1, 0, 0), -SIGABRT);
}
std::string text(dim3 d) { return std::to_string(d.x) + "." + std::to_string(d.y) + "." + std::to_string(d.z); }
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  const char* const kOrders[] = {"ascending", "descending", "seeded:17"};

  // Each size alone: the two ways say the same.
  for (const char* blocks : kOrders)
    for (const Bad& bad : kBad)
      for (const Route route : {kDirect, kWrapped}) refused(bad.name, route, {kBlockOrder, blocks}, {bad.grid, bad.threads, 0}, bad.says);

  // With a second fault run_grid keeps to that one, as before it knew these sizes. The configuration's own check comes before all of run_grid.
  for (const Bad& bad : kBad) {
    const uint32_t part = bad.threads == 32 ? 48 : 1040;
    const struct {
      const char* says;
      Set set;
      Size size;
    } kSecond[] = {
        {kWarps, {kBlockOrder, "ascending"}, {bad.grid, part, 0}},
        {"more shared memory than a block of the device may have", {kBlockOrder, "ascending"}, {bad.grid, bad.threads, 101377}},
        {"the test's shared region is too small", {kBlockOrder, "ascending"}, {bad.grid, bad.threads, kShared + 1}},
        {"invalid block order", {kBlockOrder, "reverse"}, {bad.grid, bad.threads, 0}},
        {"invalid warp order", {kWarpOrder, "reverse"}, {bad.grid, bad.threads, 0}},
    };
    for (const auto& second : kSecond)
      for (const Route route : {kDirect, kWrapped})
        refused(std::string(bad.name) + " and: " + second.says, route, second.set, second.size, route == kDirect ? second.says : bad.says);
  }

  // More blocks than the seeded order can count. In another order it is a grid like any other that is too large.
  const Size uncountable = {dim3(UINT32_MAX, UINT32_MAX, 2), 32, 0};
  for (const char* blocks : {"seeded:1", "ascending"})
    for (const Route route : {kDirect, kWrapped})
      refused("too many blocks to count", route, {kBlockOrder, blocks}, uncountable,
              route == kDirect && blocks[0] == 's' ? "too many blocks for seeded order" : kGrid);

  // The largest sizes start. The first block of the two fixed orders is a corner of the grid. seeded:17 begins where its first number leads to, and
  // these are from a model of it.
  const struct {
    const char* name;
    dim3 grid;
    uint32_t threads;
    dim3 seeded;
  } kLargest[] = {
      {"2147483647 blocks in x", dim3(kMaxX, 1, 1), 32, dim3(1945255269, 0, 0)},
      {"65535 blocks in y", dim3(1, kMaxYZ, 1), 32, dim3(0, 15717, 0)},
      {"65535 blocks in z", dim3(1, 1, kMaxYZ), 32, dim3(0, 0, 15717)},
      {"the largest grid", dim3(kMaxX, kMaxYZ, kMaxYZ), 1024, dim3(2001758215, 11776, 862)},
      {"a block of 1024 threads", dim3(1, 1, 1), 1024, dim3(0, 0, 0)},
  };
  for (const auto& most : kLargest)
    for (const char* blocks : kOrders) {
      const dim3 g = most.grid, at = blocks[0] == 'a' ? dim3(0, 0, 0) : blocks[0] == 'd' ? dim3(g.x - 1, g.y - 1, g.z - 1) : most.seeded;
      const std::string want = "in block " + text(at) + " of " + text(g) + " with " + std::to_string(most.threads) + " threads\n" + told(2, 1, 1);
      for (const Route route : {kDirect, kWrapped})
        expect(std::string(most.name) + " by " + kRoutes[route], {kBlockOrder, blocks}, [=] { at_last(route, {g, most.threads, 0}); }, want, 4);
    }

  // Small grids run to their end, the same by both ways. A stop in a thread leaves the launch counted.
  for (const char* blocks : kOrders)
    for (const uint32_t threads : {32u, 1024u})
      expect("3 x 2 x 4 blocks of " + std::to_string(threads), {kBlockOrder, blocks}, [=] { by_both_routes(threads); }, "49163 words, 0 unlike\n", 0);
  for (const Route route : {kDirect, kWrapped})
    expect(std::string("a body that stops, by ") + kRoutes[route], {kBlockOrder, "ascending"}, [=] { launch(route, {2, 32, 0}, body_that_stops); },
           stop_at("an instruction the emulator does not have", "block 1.0.0, thread 5, warp 0, lane 5") + told(2, 1, 1), -SIGABRT);

  // From a lane the place of the launch is told, not its size.
  for (const Bad& bad : kBad)
    for (const Route route : {kDirect, kWrapped})
      expect(std::string(bad.name) + " from a lane, by " + kRoutes[route], {kBlockOrder, "ascending"},
             [=] {
               inner_route = route;
               inner_size = {bad.grid, bad.threads, 0};
               emu::run_grid(2, 64, 0, outer);
             },
             stop_at("a launch from inside a kernel", "block 1.0.0, thread 37, warp 1, lane 5") + told(2, 0, 1), -SIGABRT);
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
