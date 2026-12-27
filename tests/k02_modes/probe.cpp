// SPDX-License-Identifier: Apache-2.0
// Runs calls of Sparkplug's K02 launcher, whose source check.py passes as K02_SOURCE. Usage: probe SEED < CALLS > RESULTS
#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include <cuda_emu.h> /* the adapter's */
#include "api.h"

namespace {
struct Seen {
  uint32_t launches = 0, grid[3] = {}, block[3] = {}, smem = 0, words = 0, blocks = 0, order[8] = {};
  uint64_t trace = 0xcbf29ce484222325ull;  // of the order in which threads enter the kernel
} seen;
template <class... K, class... A>
void observed(SpkRt*, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args);
}  // namespace
#undef spk_launch
#define spk_launch observed
#include K02_SOURCE

namespace {
template <class... K, class... A>
void observed(SpkRt*, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  seen.launches++;
  const uint32_t g[3] = {grid.x, grid.y, grid.z}, b[3] = {block.x, block.y, block.z};
  memcpy(seen.grid, g, sizeof g);
  memcpy(seen.block, b, sizeof b);
  seen.smem = (uint32_t)smem;
  seen.words = kernel == k_resid_norm<2> ? 2 : kernel == k_resid_norm<4> ? 4 : 0;
  emu::run_grid(grid, block, smem, [&] {
    if (threadIdx.x == 0u && seen.blocks < 8u) seen.order[seen.blocks++] = blockIdx.x;
    seen.trace = (seen.trace ^ (blockIdx.x << 16 | threadIdx.x)) * 0x100000001b3ull;
    kernel(args...);
  });
}

struct Call {
  int64_t at[7];  // streams, update, out_a, out_b, plain_in, weight_a, weight_b: offsets into memory, or -1 for null
  float gains[12], eps;
  uint32_t ops, rows, d, null_args, bytes;
};
static_assert(sizeof(Call) == 128, "check.py packs this");
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::require_build();
  emu::B.rng = strtoull(argv[1], nullptr, 10);
  static thread_local uint8_t shared[4096];  // the kernel asks for none: room for the emulator's guard
  emu::shared_region(shared, sizeof shared);
  Call c;
  while (fread(&c, sizeof c, 1, stdin) == 1) {
    std::vector<uint4> memory(c.bytes / 16);
    if (c.bytes % 16 || fread(memory.data(), 1, c.bytes, stdin) != c.bytes) return 2;
    void* p[7];
    for (int i = 0; i < 7; i++) p[i] = c.at[i] < 0 ? nullptr : (uint8_t*)memory.data() + c.at[i];
    SpkResidNormArgs a = {};
    a.streams = p[0], a.update = p[1], a.out_a = p[2], a.out_b = p[3], a.plain_in = p[4], a.weight_a = p[5], a.weight_b = p[6];
    memcpy(a.write_gain, c.gains, 12);
    memcpy(a.retain, c.gains + 3, 12);
    memcpy(a.read_a, c.gains + 6, 12);
    memcpy(a.read_b, c.gains + 9, 12);
    a.eps = c.eps, a.ops = c.ops, a.rows = c.rows, a.d_model = c.d;
    seen = Seen();
    SpkRt* rt = emu::runtime(1);
    const int32_t status = spk_k_resid_norm(rt, c.null_args ? nullptr : &a);
    char message[256] = {};
    snprintf(message, sizeof message, "%.255s", rt->err);
    fwrite(&status, 4, 1, stdout);
    fwrite(&seen.launches, 4, 18, stdout);
    fwrite(&seen.trace, 8, 1, stdout);
    fwrite(message, 1, sizeof message, stdout);
    fwrite(memory.data(), 1, c.bytes, stdout);
  }
  return ferror(stdin) || fflush(stdout) ? 2 : 0;
}
