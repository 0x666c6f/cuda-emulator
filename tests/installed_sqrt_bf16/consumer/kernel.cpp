// As a kernel's source file has it: the emulator, the PTX traps, and then the new header.
#include <cstdio>

#include <api.h>
#include <cuda_builtins.h>
#include <ptx_traps.h>
#include <sqrt_bf16_rn.h>

#include "words.h"

static_assert(CUDA_EMULATOR_API == 1 && CUDA_EMULATOR_ABI == 2, "installed_sqrt_bf16: these headers are not of API 1 and ABI 2");

// A lane computes its case and hands the words to its neighbour, which stores them.
static void lanes(Words *cases, uint32_t n) {
  const uint32_t at = blockIdx.x * 32 + threadIdx.x, from = at ^ 1u;
  const Words mine = at < n ? cases[at] : Words{'s', 0, 0, {0, 0, 0}};
  const float a = __uint_as_float(mine.a), b = __uint_as_float(mine.b);
  uint32_t out[3] = {};
  if (mine.op == 's') {
    out[0] = __float_as_uint(__fsqrt_rn(a));
  } else {
    out[0] = emu::bf16_rn(a);
    out[1] = emu::bf16_rn(b);
    out[2] = emu::bf16x2_rn(a, b);
  }
  __syncthreads();
  for (int k = 0; k < 3; ++k) {
    const uint32_t theirs = __shfl_xor_sync(0xffffffffu, out[k], 1);
    if (from < n) cases[from].out[k] = theirs;
  }
}

void kernel(std::vector<Words> &cases) {
  emu::require_build();
  uint32_t built[2] = {};
  const uint32_t have = cuda_emulator_layout(built, 2);
  std::printf("library: API %u, ABI %u, %u layout words\n", built[0], built[1], have);
  Words *const data = cases.data();
  const uint32_t n = uint32_t(cases.size());
  // run_grid checks 4096 guard bytes behind the block's shared memory, also when a kernel asks for none.
  alignas(128) static uint32_t shared_guard[1024];
  emu::shared_region(shared_guard, sizeof shared_guard);
  emu::run_grid(dim3((n + 31) / 32), dim3(32), 0, [=] { lanes(data, n); });
}
