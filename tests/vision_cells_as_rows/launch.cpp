// SPDX-License-Identifier: Apache-2.0
// Observe the production launch boundary. No expected output enters this executable.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <api.h>
#include <cuda_emu.h>
#include "sparkplug_vision.h"

namespace {
constexpr unsigned pad = 32;
unsigned attempts, grids;
size_t nx, ny;
alignas(128) thread_local unsigned char shared_guard[4096];

void observe(SpkRt* rt, void (*kernel)(SpkVisUnfoldArgs), dim3 grid, dim3 block,
             size_t shared, SpkVisUnfoldArgs a) {
  ++attempts;
  // In refusal mode never dispatch, even if a broken validator accepts a huge grid.
  if (!ny) return;
  if (attempts != 1 || uint64_t(a.rows) * a.cols * a.side * a.side * a.channels != nx ||
      uint64_t(a.rows) * a.cols * a.stride != ny || grid.x != (ny + 255) / 256 ||
      grid.y != 1 || grid.z != 1 || block.x != 256 || block.y != 1 || block.z != 1 || shared)
    emu::stop("unexpected unfold geometry");
  emu::shared_region(shared_guard, sizeof shared_guard);
  emu::launch(rt, kernel, grid, block, shared, a);
  ++grids;
}
}  // namespace

#undef spk_launch
#define spk_launch observe
#include "unfold.inc"
#undef spk_launch

namespace {
int refusals() {
  float x[128], y[128], before[128];
  memset(before, 0x55, sizeof before);
  memcpy(x, before, sizeof x);
  memcpy(y, before, sizeof y);
  const SpkVisUnfoldArgs good{x + pad, y + pad, 1, 1, 2, 3, 12, 0};
  unsigned count = 0;
  auto reject = [&](SpkVisUnfoldArgs a, const char* diagnostic) {
    SpkRt rt{};
    const auto rc = spk_v_unfold(&rt, &a);
    if (rc != SPK_E_INVALID || !strstr(rt.err, diagnostic) || attempts || grids ||
        memcmp(x, before, sizeof x) || memcmp(y, before, sizeof y))
      return false;
    ++count;
    return true;
  };
  auto a = good;
  a.x = nullptr;
  if (!reject(a, "nothing to gather")) return 1;
  a = good;
  a.y = x + pad;
  if (!reject(a, "nothing to gather")) return 1;
  a = good;
  a.rows = 0;
  if (!reject(a, "nothing to gather")) return 1;
  a = good;
  a.stride = 11;
  if (!reject(a, "rows of 11")) return 1;
  a = good;
  a.cols = 4097;
  if (!reject(a, "1 by 4097")) return 1;
  a = good;
  a.stride = (1u << 20) + 1;
  if (!reject(a, "rows of 1048577")) return 1;
  a = good;
  a.rows = a.cols = 4096;
  a.stride = 32768;  // 2^31 blocks, exactly one beyond the launch bound.
  if (!reject(a, "2147483648 blocks")) return 1;
  printf("%u invalid calls, %u attempts, %u grids, unchanged buffers\n", count, attempts, grids);
  return 0;
}

bool read_exact(std::vector<float>& data) {
  return fread(data.data(), sizeof(float), data.size(), stdin) == data.size();
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  if (argc != 2) return 2;
  if (!strcmp(argv[1], "refuse")) return refusals();
  if (strcmp(argv[1], "run")) return 2;
  uint32_t header[7];
  if (fread(header, sizeof(uint32_t), 7, stdin) != 7) return 2;
  auto [rows, cols, side, channels, stride, interleaved, seed] = header;
  // Bound allocation and reject short/trailing packets before launching.
  if (!rows || rows > 55 || !cols || cols > 34 || !side || side > 14 ||
      !channels || channels > 256 || stride < channels * side * side || stride > 1024 ||
      interleaved > 1 || !seed) return 2;
  nx = size_t(rows) * cols * side * side * channels;
  ny = size_t(rows) * cols * stride;
  std::vector<float> x(nx + 2 * pad), y(ny + 2 * pad);
  if (!read_exact(x) || !read_exact(y) || fgetc(stdin) != EOF || ferror(stdin)) return 2;
  SpkRt rt{};
  SpkVisUnfoldArgs a{x.data() + pad, y.data() + pad, rows, cols, side, channels, stride, interleaved};
  emu::B.rng = seed;
  if (spk_v_unfold(&rt, &a) != SPK_OK || rt.err[0] || attempts != 1 || grids != 1) return 1;
  for (const auto* data : {&x, &y})
    if (fwrite(data->data(), sizeof(float), data->size(), stdout) != data->size()) return 1;
  return fflush(stdout) == 0 ? 0 : 1;
}
