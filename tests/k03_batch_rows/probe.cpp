// SPDX-License-Identifier: Apache-2.0
// One Sparkplug K03 file, which check.py passes as K03_SOURCE, with its launches watched. Built twice: k03_batch.cu, and
// k03_linear.cu with PROBE_MAIN. Usage: probe SEED < CALLS > RESULTS
#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include <cuda_emu.h> /* the adapter's */
#include "api.h"

struct Launch {
  uint32_t kernel, alone, grid[3], threads, smem;
};
struct Seen {
  uint32_t launches = 0;
  Launch launch[2] = {};
  uint32_t blocks = 0, order[8] = {};      // of the first launch
  uint64_t trace = 0xcbf29ce484222325ull;  // of the order in which threads enter the kernels
};
extern Seen seen;

namespace {
// What the file's `extern __shared__` array names
constexpr size_t kShared = 128u << 10;
#ifdef PROBE_MAIN
alignas(128) thread_local uint32_t smem[kShared / 4u];
#define SHARED smem
#else
alignas(128) thread_local unsigned long long smem8[kShared / 8u];
#define SHARED smem8
#endif

template <class... K, class... A>
void observed(uint32_t alone, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args);
}  // namespace
#undef spk_launch
#define spk_launch(rt, ...) observed(0, __VA_ARGS__)
#define spk_launch_alone(rt, ...) observed(1, __VA_ARGS__)
#include K03_SOURCE

namespace {
// 0 for a kernel that no case should reach
template <class P>
uint32_t number(void (*kernel)(P)) {
#ifdef PROBE_MAIN
  if constexpr (std::is_same<P, LinP>::value) return kernel == k_linear_decode<W_INT4> ? 300 : kernel == k_linear_decode<W_MXFP8> ? 310 : 0;
#else
  void (*const batch[2][4])(BatchP) = {
      {k_linear_fp16_batch<W_INT4, 1, 16>, k_linear_fp16_batch<W_INT4, 2, 16>, k_linear_fp16_batch<W_INT4, 3, 16>, k_linear_fp16_batch<W_INT4, 4, 16>},
      {k_linear_fp16_batch<W_MXFP8, 1, 16>, k_linear_fp16_batch<W_MXFP8, 2, 16>, k_linear_fp16_batch<W_MXFP8, 3, 16>, k_linear_fp16_batch<W_MXFP8, 4, 16>}};
  for (uint32_t f = 0; f < 2; f++)
    for (uint32_t b = 0; b < 4; b++)
      if (kernel == batch[f][b]) return 100 + 10 * f + b + 1;
  if (kernel == k_linear_parts) return 200;
#endif
  return 0;
}
template <class... P>
uint32_t number(void (*)(P...)) { return 0; }

template <class... K, class... A>
void observed(uint32_t alone, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  const uint32_t at = seen.launches++;
  if (at < 2u) seen.launch[at] = {number(kernel), alone, {grid.x, grid.y, grid.z}, block.x, (uint32_t)bytes};
  emu::shared_region(SHARED, kShared);
  emu::run_grid(grid, block, bytes, [&] {
    const uint32_t b = blockIdx.y * gridDim.x + blockIdx.x;
    if (threadIdx.x == 0u && at == 0u && seen.blocks < 8u) seen.order[seen.blocks++] = b;
    seen.trace = (seen.trace ^ (at << 28 | b << 12 | threadIdx.x)) * 0x100000001b3ull;
    kernel(args...);
  });
}
}  // namespace

#ifdef PROBE_MAIN
Seen seen;

// Prefill's other path, which a step never takes.
bool spk_linear_fp8_takes(const SpkLinearArgs*) { emu::stop("prefill's path in a step"); }
SpkStatus spk_linear_fp8(SpkRt*, const SpkLinearArgs*) { emu::stop("prefill's path in a step"); }

namespace {
struct Call {
  int64_t at[6];  // weight, x, y, add, and the two lanes' sums: offsets into memory, or -1 for null
  uint64_t stride, mask, weight_bytes;
  uint32_t format, n, k, rows, epilogue, ksplit, lane, forked, room, bytes;
};
static_assert(sizeof(Call) == 112, "check.py packs this");
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::require_build();
  emu::B.rng = strtoull(argv[1], nullptr, 10);
  Call c;
  while (fread(&c, sizeof c, 1, stdin) == 1) {
    std::vector<uint4> memory(c.bytes / 16);
    if (c.bytes % 16 || fread(memory.data(), 1, c.bytes, stdin) != c.bytes) return 2;
    void* p[6];
    for (int i = 0; i < 6; i++) p[i] = c.at[i] < 0 ? nullptr : (uint8_t*)memory.data() + c.at[i];
    SpkLinearArgs a = {};
    a.w.dev = p[0], a.w.bytes = c.weight_bytes, a.w.stride_bytes = c.stride;
    a.w.format = c.format, a.w.n = c.n, a.w.k = c.k, a.w.group = 32, a.w.tile_rows = 16;
    a.x = p[1], a.y = p[2], a.add = p[3], a.wht_sign_mask = c.mask;
    a.epilogue = c.epilogue, a.rows = c.rows, a.row_sel = SPK_ROWS_ALL, a.ksplit = c.ksplit;
    emu::weights(p[0], c.weight_bytes);
    static SpkRt* const rt = emu::runtime(1);
    rt->err[0] = 0;
    rt->linear_parts[0] = p[4], rt->linear_parts[1] = p[5];
    rt->lane = (int)c.lane, rt->forked = (int)c.forked, rt->room = (int)c.room;
    seen = Seen();
    const int32_t head[2] = {spk_k_linear_decode(rt, &a), rt->room};
    char message[256] = {};
    snprintf(message, sizeof message, "%.255s", rt->err);
    fwrite(head, 4, 2, stdout);
    fwrite(&seen.launches, 4, 24, stdout);
    fwrite(&seen.trace, 8, 1, stdout);
    fwrite(message, 1, sizeof message, stdout);
    fwrite(memory.data(), 1, c.bytes, stdout);
  }
  return ferror(stdin) || fflush(stdout) ? 2 : 0;
}
#endif
