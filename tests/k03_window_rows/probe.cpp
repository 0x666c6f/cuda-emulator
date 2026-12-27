// SPDX-License-Identifier: Apache-2.0
// Sparkplug's k03_linear.cu, whose decode launcher (K03) is called and watched. It computes and judges nothing: oracle.py has
// the inputs and the expected results. Usage: probe SEED < CALL > RESULT
#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include <cuda_emu.h> /* the adapter's */
#include "../k03_int_mma/int_mma.h"
#include "api.h"
#include "k03_linear.cuh"
#ifdef SPARKPLUG_EMU_SHARED_RACES
#include "shared_races.h"
#endif

namespace {
struct Seen {
  uint32_t launches = 0, launch[8] = {};  // rows, grid, threads, bytes of shared memory, column ranges, rounds; 1 for the window's kernel
  uint64_t trace = 0xcbf29ce484222325ull;  // of the order in which threads enter the kernel
} seen;

constexpr size_t kShared = 128u << 10;
alignas(128) thread_local uint32_t smem[kShared / 4u];  // what the kernels' `extern __shared__` array names

template <class... K, class... A>
void observed(const char*, void (*)(K...), dim3, dim3, size_t, const A&...) { emu::stop("a kernel that is not K03's for INT4"); }
void observed(const char* name, void (*kernel)(LinP), dim3 grid, dim3 block, size_t bytes, const LinP& p) {
  const bool window = !strcmp(name, "k_linear_u4_rows<R>");
  if (!window && strcmp(name, "k_linear_u4")) emu::stop("a kernel that is not K03's for INT4");
  if (seen.launches++) emu::stop("a second launch");
  if (grid.y != 1u || grid.z != 1u || block.y != 1u || block.z != 1u) emu::stop("a launch in more than one dimension");
  const uint32_t launch[8] = {p.m, grid.x, block.x, (uint32_t)bytes, p.ksplit, p.rounds, window, 0};
  memcpy(seen.launch, launch, sizeof launch);
  emu::shared_region(smem, kShared);
  emu::run_grid(grid, block, bytes, [&] {
    seen.trace = (seen.trace ^ (blockIdx.x << 12 | threadIdx.x)) * 0x100000001b3ull;
    kernel(p);
  });
}
}  // namespace

#undef spk_launch
#define spk_launch(rt, kernel, ...) observed(#kernel, kernel, __VA_ARGS__)

// The PTX statements of the file, by line. check.py has its digest, and one on another line does not compile.
#undef asm
#undef volatile
#define PTX_AT(line) PTX_##line
#define PTX_ON(line) PTX_AT(line)
#define volatile(...) ("" : : "r"((PTX_ON(__LINE__), 0)))
#define PTX_168 k03_int_mma::mma<4>(d, a0, a1, a2, a3, b0, b1)
#define PTX_355 k03_int_mma::mma<8>(d, a0, a1, a2, a3, b0, b1)
#define PTX_426 (void)cw  // a hint for the L2 cache
#define PTX_613 emu::no_instruction()
#define PTX_619 emu::no_instruction()
#define PTX_688 emu::no_instruction()
#include "k03_linear.cu"
#undef volatile

// k03_batch.cu answers whether a call is for the batch kernels: ../k03_batch_selector.h. The FP8 kernels are for prefill only.
bool spk_linear_fp8_takes(const SpkLinearArgs*) { emu::stop("the FP8 kernels"); }
SpkStatus spk_linear_fp8(SpkRt*, const SpkLinearArgs*) { emu::stop("the FP8 kernels"); }

namespace {
struct Call {
  int64_t at[4];  // weight, x, add, y: offsets into memory
  uint64_t stride, weight_bytes;
  uint32_t n, k, rows, epilogue, bytes;
};
static_assert(sizeof(Call) == 72, "check.py packs this");
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::require_build();
  emu::B.rng = strtoull(argv[1], nullptr, 10);
  Call c;
  if (fread(&c, sizeof c, 1, stdin) != 1) return 2;
  std::vector<uint4> memory(c.bytes / 16);
  uint8_t* const base = (uint8_t*)memory.data();
  if (c.bytes % 16 || fread(base, 1, c.bytes, stdin) != c.bytes) return 2;

  SpkLinearArgs a = {};
  a.w.dev = base + c.at[0], a.w.bytes = c.weight_bytes, a.w.stride_bytes = c.stride;
  a.w.format = SPK_FMT_INT4G32_T16, a.w.n = c.n, a.w.k = c.k, a.w.group = 32, a.w.tile_rows = 16;
  a.x = base + c.at[1], a.add = base + c.at[2], a.y = base + c.at[3];
  a.epilogue = c.epilogue, a.rows = c.rows, a.row_sel = SPK_ROWS_ALL;

  emu::weights(base + c.at[0], c.weight_bytes);
  SpkRt* const rt = emu::runtime(48);
  const int32_t status = spk_k_linear_decode(rt, &a);
  uint64_t checked = 0;
#ifdef SPARKPLUG_EMU_SHARED_RACES
  checked = emu::shared_accesses_checked();
#endif
  char message[256] = {};
  snprintf(message, sizeof message, "%.255s", rt->err);
  fwrite(&status, 4, 1, stdout);
  fwrite(&seen.launches, 4, 9, stdout);
  fwrite(&seen.trace, 8, 1, stdout);
  fwrite(&checked, 8, 1, stdout);
  fwrite(message, 1, sizeof message, stdout);
  fwrite(base, 1, c.bytes, stdout);
  return fflush(stdout) || ferror(stdout) ? 2 : 0;
}
