// emu::launch_count: one for each grid that starts, by whatever way it was launched; none for a launch that is refused.
#include "api.h"
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <thread>

namespace {
alignas(128) thread_local uint8_t region[4096 + 64];
uint32_t blocks = 0;
void k_blocks(uint32_t* n) {
  if (threadIdx.x == 0) ++*n;
}

// A launcher's own way to cudaLaunchKernelEx, which a log that wraps only the launchers' usual names does not see.
void launch_as(dim3 grid) {
  const cudaLaunchConfig_t c = {grid, 32, 0, nullptr, nullptr, 0};
  cudaLaunchKernelEx(&c, k_blocks, &blocks);
}
bool is(const char* what, uint64_t got, uint64_t want) {
  if (got != want) printf("%s: %llu, not %llu\n", what, (unsigned long long)got, (unsigned long long)want);
  return got == want;
}
}  // namespace

int main(int argc, char** argv) {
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
  if (argc > 1) {
    if (!ok) return 2;
    if (argc == 4 && (!strcmp(argv[1], "active") || !strcmp(argv[1], "switch"))) {
      if (setenv("CUDA_EMU_ACTIVE_BLOCKS", !strcmp(argv[1], "active") ? argv[2] : "2", 1)) return 3;
      if (!strcmp(argv[1], "switch") && setenv("CUDA_EMU_BLOCK_SWITCH_SEED", argv[2], 1)) return 3;
      auto unexpected = +[] { exit(4); };
      if (!strcmp(argv[3], "direct")) emu::run_grid(2, 32, 0, unexpected);
      else {
        const cudaLaunchConfig_t config = {2, 32, 0, nullptr, nullptr, 0};
        cudaLaunchKernelEx(&config, unexpected);
      }
      return 5;
    }
    if (argc == 3 && setenv("CUDA_EMU_BLOCK_ORDER", argv[2], 1)) return 3;
    // No refused grid may enter its body. A stop after entry must see the new count.
    auto unexpected = +[] { exit(4); };
    if (!strcmp(argv[1], "body")) {
      emu::run_grid(2, 32, 0, [] { if (threadIdx.x == 0) emu::no_instruction(); });
    } else if (!strcmp(argv[1], "body_interleaved")) {
      emu::set_active_blocks(2);
      emu::run_grid(2, 32, 0, [] { if (blockIdx.x == 1 && threadIdx.x == 0) emu::no_instruction(); });
    } else if (!strcmp(argv[1], "wrapper")) {
      const cudaLaunchConfig_t config = {2, 32, 0, nullptr, nullptr, 0};
      cudaLaunchKernelEx(&config, unexpected);
    } else {
      const dim3 grid = !strcmp(argv[1], "overflow") ? dim3(UINT32_MAX, UINT32_MAX, 2) : dim3(2);
      emu::run_grid(grid, !strcmp(argv[1], "threads") ? 33 : 32, 0, unexpected);
    }
    return 5;
  }
  puts(ok ? "launch count: ok" : "FAIL");
  return !ok;
}
