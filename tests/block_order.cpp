// SPDX-License-Identifier: Apache-2.0
#include "api.h"
#include "cuda_builtins.h"
#include "launch_ex.h"

namespace {
constexpr char key[] = "CUDA_EMU_BLOCK_ORDER";
uint8_t shared[4096];

void select_order(const char* mode) {
  if (mode ? setenv(key, mode, 1) : unsetenv(key)) exit(2);
}

// Each block owns one word. An extra write by block 0 is hidden if block 1 runs last.
int second_word(bool extra) {
  int out[] = {-1, -1};
  emu::run_grid(2, 32, 0, [&] {
    if (threadIdx.x) return;
    if (blockIdx.x >= 2) exit(3);
    out[blockIdx.x] = 100 + blockIdx.x;
    if (extra && blockIdx.x == 0) out[1] = 999;
  });
  return out[0] == 100 ? out[1] : -1;
}

void trace(std::vector<unsigned>* blocks, std::vector<unsigned>* lanes) {
  if (blockIdx.x >= 3 || blockIdx.y >= 2 || blockIdx.z >= 2) exit(3);
  lanes->push_back(threadIdx.x);
  __syncthreads();
  if (!threadIdx.x) blocks->push_back(blockIdx.x + 3 * blockIdx.y + 6 * blockIdx.z);
}

bool check(const char* mode, const std::vector<unsigned>& expected, bool hidden) {
  select_order(mode);
  if (second_word(false) != 101 || second_word(true) != (hidden ? 101 : 999)) return false;
  cudaLaunchConfig_t config = {{3, 2, 2}, 64, 0, nullptr, nullptr, 0};
  static std::vector<unsigned> original;
  for (int repeat = 0; repeat < 2; ++repeat) {
    emu::B.rng = 123;
    std::vector<unsigned> blocks, lanes;
    const uint64_t before = emu::launch_count();
    cudaLaunchKernelEx(&config, trace, &blocks, &lanes);
    if (emu::launch_count() != before + 1) return false;
    if (original.empty()) original = lanes;
    if (blocks != expected || lanes.size() != 12 * 64 || lanes != original) return false;
  }
  printf("%s: control matched, overwrite %s\n", mode ? mode : "default", hidden ? "hidden" : "exposed");
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc == 2) {
    if (!strcmp(argv[1], "block_order_size")) {
      select_order("seeded:1");
      emu::run_grid({UINT32_MAX, UINT32_MAX, 2}, 32, 0, [] { exit(4); });
    }
    select_order(!strcmp(argv[1], "block_order_name") ? "reverse" : "seeded:4294967296");
    second_word(false);
    return 1;
  }
  const std::vector<unsigned> ascending = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  if (!check(nullptr, ascending, true) || !check("ascending", ascending, true)) return 1;
  if (!check("descending", {11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0}, false)) return 1;
  if (!check("seeded:17", {5, 4, 7, 9, 8, 11, 2, 6, 1, 0, 3, 10}, false)) return 1;
  if (!check("seeded:0", {0, 1, 7, 10, 3, 8, 9, 6, 4, 5, 2, 11}, true)) return 1;
  if (!check("seeded:4294967295", {11, 5, 0, 2, 9, 4, 3, 6, 8, 7, 10, 1}, false)) return 1;
  return 0;
}
