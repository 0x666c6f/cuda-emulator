// SPDX-License-Identifier: Apache-2.0
// One Sparkplug kernel file, which check.py passes as SOURCE, with its launches watched. Built three times: k02_resid_norm.cu,
// k03_batch.cu for the route K03 takes, and k03_linear.cu with PROBE_MAIN. Usage: probe SEED < CALLS > RESULTS
#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include <cuda_emu.h> /* the adapter's */
#include "api.h"

struct Seen {
  uint32_t launches = 0, launch[2][6] = {};  // kernel file, grid, threads, bytes of shared memory
  uint32_t blocks[2] = {}, order[2][8] = {};
  uint64_t trace = 0xcbf29ce484222325ull;  // of the order in which threads enter the kernels
};
extern Seen seen;

namespace {
// What the K03 files' `extern __shared__` arrays name
constexpr size_t kShared = 128u << 10;
alignas(128) thread_local uint32_t smem[kShared / 4u];
[[maybe_unused]] alignas(128) thread_local unsigned long long smem8[1];  // k03_batch.cu, which never launches here

template <class... K, class... A>
void observed(void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  const uint32_t at = seen.launches++;
  if (at > 1u) emu::stop("a third launch");
  const uint32_t launch[6] = {FILE_NUMBER, grid.x, grid.y, grid.z, block.x, (uint32_t)bytes};
  memcpy(seen.launch[at], launch, sizeof launch);
  emu::shared_region(smem, kShared);
  emu::run_grid(grid, block, bytes, [&] {
    if (threadIdx.x == 0u && seen.blocks[at] < 8u) seen.order[at][seen.blocks[at]++] = blockIdx.x;
    seen.trace = (seen.trace ^ (at << 28 | blockIdx.x << 12 | threadIdx.x)) * 0x100000001b3ull;
    kernel(args...);
  });
}
}  // namespace
#undef spk_launch
#if FILE_NUMBER == 4
#define spk_launch(rt, ...) emu::stop("a launch of the batch kernels")
#define spk_launch_alone(rt, ...) emu::stop("a launch of the batch kernels")
#else
#define spk_launch(rt, ...) observed(__VA_ARGS__)
#endif
#include SOURCE

#ifdef PROBE_MAIN
Seen seen;

// Prefill's other path, which a step never takes.
bool spk_linear_fp8_takes(const SpkLinearArgs*) { emu::stop("prefill's path in a step"); }
SpkStatus spk_linear_fp8(SpkRt*, const SpkLinearArgs*) { emu::stop("prefill's path in a step"); }

namespace {
struct Call {
  int64_t at[9];  // weight, x, add, y, streams, weight_a, weight_b, out_a, out_b: offsets into memory
  uint64_t stride, weight_bytes;
  float gains[12], eps;
  uint32_t n, k, rows, late, bytes;
};
static_assert(sizeof(Call) == 160, "check.py packs this");
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::require_build();
  emu::B.rng = strtoull(argv[1], nullptr, 10);
  Call c;
  while (fread(&c, sizeof c, 1, stdin) == 1) {
    std::vector<uint4> memory(c.bytes / 16);
    if (c.bytes % 16 || fread(memory.data(), 1, c.bytes, stdin) != c.bytes) return 2;
    void* p[9];
    for (int i = 0; i < 9; i++) p[i] = (uint8_t*)memory.data() + c.at[i];
    void *const add = p[2], *const y = p[3];

    SpkLinearArgs a = {};
    a.w.dev = p[0], a.w.bytes = c.weight_bytes, a.w.stride_bytes = c.stride;
    a.w.format = SPK_FMT_INT4G32_T16, a.w.n = c.n, a.w.k = c.k, a.w.group = 32, a.w.tile_rows = 16;
    a.x = p[1], a.y = y, a.add = add, a.rows = c.rows, a.row_sel = SPK_ROWS_ALL;
    a.epilogue = c.late ? SPK_EPI_F32 : SPK_EPI_ADD_BF16;

    SpkResidNormArgs b = {};
    b.streams = p[4], b.weight_a = p[5], b.weight_b = p[6], b.out_a = p[7], b.out_b = p[8];
    b.plain_in = c.late ? y : nullptr, b.update = c.late ? add : y;
    memcpy(b.write_gain, c.gains, 12);
    memcpy(b.retain, c.gains + 3, 12);
    memcpy(b.read_a, c.gains + 6, 12);
    memcpy(b.read_b, c.gains + 9, 12);
    b.eps = c.eps, b.rows = c.rows, b.d_model = c.n;
    b.ops = SPK_RN_WRITE | SPK_RN_READ_A | SPK_RN_READ_B | (c.late ? SPK_RN_SUM : 0);

    emu::weights(p[0], c.weight_bytes);
    static SpkRt* const rt = emu::runtime(1);
    rt->err[0] = 0;
    seen = Seen();
    int32_t status = spk_k_linear_decode(rt, &a);
    if (status == SPK_OK) status = spk_k_resid_norm(rt, &b);
    char message[256] = {};
    snprintf(message, sizeof message, "%.255s", rt->err);
    fwrite(&status, 4, 1, stdout);
    fwrite(&seen.launches, 4, 31, stdout);
    fwrite(&seen.trace, 8, 1, stdout);
    fwrite(message, 1, sizeof message, stdout);
    fwrite(memory.data(), 1, c.bytes, stdout);
  }
  return ferror(stdin) || fflush(stdout) ? 2 : 0;
}
#endif
