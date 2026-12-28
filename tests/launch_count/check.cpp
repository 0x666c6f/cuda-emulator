// emu::launch_count: one for each grid that starts, by whatever way it was launched; none for a launch that is refused.
#include "api.h"
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <sys/wait.h>
#include <unistd.h>

#include <thread>

namespace {
alignas(128) thread_local uint8_t region[4096 + 64];
uint32_t blocks = 0;
void k_blocks(uint32_t* n) {
  if (threadIdx.x == 0) ++*n;
}

// A launcher's own way to cudaLaunchKernelEx, which a log that wraps only the launchers' usual names does not see: how Sparkplug's
// k08_columns.cu launches k_w2_columns (spk_launch_as).
void launch_as(dim3 grid) {
  const cudaLaunchConfig_t c = {grid, 32, 0, nullptr, nullptr, 0};
  cudaLaunchKernelEx(&c, k_blocks, &blocks);
}
bool is(const char* what, uint64_t got, uint64_t want) {
  if (got != want) printf("%s: %llu, not %llu\n", what, (unsigned long long)got, (unsigned long long)want);
  return got == want;
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  bool ok = is("at the start", emu::launch_count(), 0);
  emu::run_grid(3, 32, 0, [] { k_blocks(&blocks); });
  ok &= is("after run_grid", emu::launch_count(), 1);
  uint64_t logged = 1;
  launch_as(5);  // not logged
  ok &= is("launches that the log does not have", emu::launch_count() - logged, 1);
  launch_as(dim3(2, 2, 2));
  ok &= is("after three grids", emu::launch_count(), 3) & is("their blocks", blocks, 3 + 5 + 8);
  uint64_t other = 9;
  std::thread([&] {
    emu::shared_region(region, sizeof region);
    other = emu::launch_count();
    emu::run_grid(1, 32, 0, [] {});
    other = other * 10 + emu::launch_count();
  }).join();
  ok &= is("another thread's own", other, 1) & is("this thread's", emu::launch_count(), 3);
  // A refusal ends the process before the grid is counted.
  int end[2];
  if (pipe(end)) return 2;
  if (fork() == 0) {
    static int to = end[1];
    signal(SIGABRT, [](int) {
      const uint64_t n = emu::launch_count();
      _exit(write(to, &n, sizeof n) == sizeof n ? 0 : 3);
    });
    if (!freopen("/dev/null", "w", stderr)) _exit(4);
    emu::run_grid(1, 33, 0, [] {});
    _exit(5);
  }
  uint64_t refused = 99;
  close(end[1]);
  int status = 1;
  ok &= read(end[0], &refused, sizeof refused) == sizeof refused && wait(&status) > 0 && status == 0;
  ok &= is("at a refusal", refused, 3);
  puts(ok ? "launch count: ok" : "FAIL");
  return !ok;
}
