// SPDX-License-Identifier: Apache-2.0
// Sparkplug's unchanged k03_linear.cu, whose prefill launcher (K04) is called and watched. It computes and judges nothing:
// check.py has the inputs and the expected results. Usage: probe SEED < CALLS > RESULTS
#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include <cuda_emu.h> /* the adapter's */
#include "api.h"
#include "mma_exact.h"

namespace {
struct Seen {
  uint32_t launches = 0, launch[5] = {}, direct = 0;  // grid, threads, bytes of shared memory; Y is written from the registers
  uint32_t blocks = 0, order[16] = {};
  uint64_t trace = 0xcbf29ce484222325ull;  // of the order in which threads enter the kernel
} seen;

// What the kernels' `extern __shared__` array names
constexpr size_t kShared = 128u << 10;
alignas(128) thread_local uint32_t smem[kShared / 4u];

// Only k_linear_gemm has a second parameter with `direct` in it.
template <class T>
auto way(const T& out, int) -> decltype(uint32_t(out.direct)) { return out.direct; }
template <class T>
uint32_t way(const T&, long) { emu::stop("a launch of another kernel than prefill's"); }

template <class... K, class... A>
void observed(void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  if (seen.launches++) emu::stop("a second launch");
  const uint32_t launch[5] = {grid.x, grid.y, grid.z, block.x, (uint32_t)bytes};
  memcpy(seen.launch, launch, sizeof launch);
  seen.direct = way((args, ...), 0);
  emu::shared_region(smem, kShared);
  emu::run_grid(grid, block, bytes, [&] {
    const uint32_t at = (blockIdx.z * grid.y + blockIdx.y) * grid.x + blockIdx.x;
    if (threadIdx.x == 0u) {
      if (seen.blocks == 16u) emu::stop("more than 16 blocks");
      seen.order[seen.blocks++] = at;
    }
    seen.trace = (seen.trace ^ (at << 12 | threadIdx.x)) * 0x100000001b3ull;
    kernel(args...);
  });
}

constexpr bool same(const char* a, const char* b) {
  while (*a && *a == *b) a++, b++;
  return *a == *b;
}
template <bool KNOWN>
void ptx() { static_assert(KNOWN, "PTX that this probe does not know"); }

// add.rn.bf16x2 where both sums are exact, which it checks
uint32_t bf16x2_exact_add(uint32_t a, uint32_t b) {
  const uint32_t lo = __float_as_uint(__uint_as_float(a << 16) + __uint_as_float(b << 16));
  const uint32_t hi = __float_as_uint(__uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u));
  if ((lo | hi) & 0xFFFFu) emu::stop("a sum of two BF16 that is not exact");
  return hi | lo >> 16;
}
// GemmTile<W_INT4> puts scales and zero points in the warp's scratch, a word a lane, and right after that each lane reads words
// of other lanes. No barrier or instruction of the whole warp is between the two, and the emulator lets one lane run ahead until
// there is one. So the lanes meet here at the load between the two, as the lanes of a warp do that runs in step.
void nothing(emu::Lane* const*) {}
template <bool MEET, class T>
T loaded(T v) {
#ifndef LANES_RUN_AHEAD
  if constexpr (MEET) emu::warp_op(nothing, nullptr, 0);
#endif
  return v;
}
}  // namespace

#undef spk_launch
#define spk_launch(rt, ...) observed(__VA_ARGS__)
#define __ldg(...) loaded<same(#__VA_ARGS__, "tw + (2u * g + 3u) * 32u")>(__ldg(__VA_ARGS__))

// The PTX of the file, by the line of each statement. One of another line or another text does not compile.
#undef asm
#undef volatile
#define PTX_AT(line) PTX_##line
#define PTX_ON(line) PTX_AT(line)
#define asm(...) PTX_ON(__LINE__)(#__VA_ARGS__)
#define volatile(...) ("" : : "r"((PTX_ON(__LINE__)(#__VA_ARGS__), 0)))
#define PTX_168(text) emu::no_instruction()  // the integer kernels', which prefill does not launch
#define PTX_355(text) emu::no_instruction()
#define PTX_426(text) emu::no_instruction()
#define MMA "\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
#define PTX_613(text)                                                                                                        \
  (ptx<same(text, MMA "{%10,%10,%10,%10};\\n\" : \"=f\"(c[0]), \"=f\"(c[1]), \"=f\"(c[2]), \"=f\"(c[3]) : \"r\"(a[0]), "     \
                      "\"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1), \"f\"(zero)")>(),                        \
   (void)zero, emu::mma_exact::mma_bf16(c, a, b0, b1))
#define PTX_619(text)                                                                                                        \
  (ptx<same(text, MMA "{%0,%1,%2,%3};\\n\" : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3]) : \"r\"(a[0]), "         \
                      "\"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1)")>(),                                     \
   emu::mma_exact::mma_bf16_acc(c, a, b0, b1))
#define PTX_688(text)                                                                                                        \
  (ptx<same(text, "\"add.rn.bf16x2 %0, %1, %2;\" : \"=r\"(r) : \"r\"((two & 0x000F000Fu) | 0x43004300u), \"r\"(minus)")>(),  \
   r = bf16x2_exact_add((two & 0x000F000Fu) | 0x43004300u, minus))
#include "k03_linear.cu"
#undef asm
#undef volatile

// The launcher's other ways. A call without SPK_LINEAR_FP8 is not for the FP8 kernels, and a prefill is not for the batch ones.
bool spk_linear_fp8_takes(const SpkLinearArgs* a) {
  if (a->reserved) emu::stop("a call that asks for FP8");
  return false;
}
SpkStatus spk_linear_fp8(SpkRt*, const SpkLinearArgs*) { emu::stop("the FP8 kernels"); }
bool spk_linear_batch_takes(const SpkLinearArgs*) { emu::stop("a step's kernels in a prefill"); }
SpkStatus spk_linear_batch(SpkRt*, const SpkLinearArgs*, bool) { emu::stop("a step's kernels in a prefill"); }

namespace {
struct Call {
  int64_t at[4];  // weight, x, add, y: offsets into memory
  uint64_t stride, weight_bytes;
  uint32_t n, k, rows, bytes;
};
static_assert(sizeof(Call) == 64, "check.py packs this");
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
  a.epilogue = SPK_EPI_F32, a.rows = c.rows, a.row_sel = SPK_ROWS_ALL;

  emu::weights(base + c.at[0], c.weight_bytes);
  SpkRt* const rt = emu::runtime(1);
  const int32_t status = spk_k_linear_prefill(rt, &a);
  char message[256] = {};
  snprintf(message, sizeof message, "%.255s", rt->err);
  fwrite(&status, 4, 1, stdout);
  fwrite(&seen.launches, 4, 24, stdout);
  fwrite(&seen.trace, 8, 1, stdout);
  fwrite(message, 1, sizeof message, stdout);
  fwrite(base, 1, c.bytes, stdout);
  return fflush(stdout) || ferror(stdout) ? 2 : 0;
}
