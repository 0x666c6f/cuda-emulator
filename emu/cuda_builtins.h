#ifndef SPARKPLUG_CUDA_SIM_BUILTINS_H
#define SPARKPLUG_CUDA_SIM_BUILTINS_H

#include "cuda_emu.h"

/* ---- the names device code uses ------------------------------------------------------------------------------ */

#define threadIdx (emu::B.cur->tid)
#define blockIdx (emu::B.idx)
#define gridDim (emu::B.grid)
#define blockDim (emu::B.dims)
/* Each expansion has a variable of its own, and its address is the same for all threads. */
#define __syncthreads()        \
  ([] {                        \
    static char here;          \
    emu::block_sync(&here);    \
  }())
#define __syncwarp() ((void)emu::warp_op(emu::sync_warp, nullptr, 0))
#define __shfl_xor_sync(mask, v, o) emu::shuffle<0>((mask), (v), (uint32_t)(o))
#define __shfl_up_sync(mask, v, o) emu::shuffle<1>((mask), (v), (uint32_t)(o))
static inline uint32_t __ballot_sync(uint32_t mask, bool p) {
  if (mask != 0xFFFFFFFFu) emu::stop("a ballot over part of a warp");
  const uint32_t in = p;
  return emu::warp_op(emu::ballot_warp, &in, 1).out[0];
}

namespace emu {

/* 32-bit leading-zero count (`clz.b32` / K11 live masks); 0 gives 32 without UB.
 * Kept in `emu::` by default so translation units with a local `__clz` (such as
 * Sparkplug `k11_emu.cpp:23`) do not collide. Define `SPARKPLUG_EMU_ENABLE_CLZ`
 * before including `cuda_builtins.h` to opt into `uint32_t __clz(uint32_t)`. */
inline constexpr uint32_t clz(uint32_t v) noexcept {
  if (v == 0u) return 32u;
  uint32_t n = 0u;
  if ((v & 0xFFFF0000u) == 0u) {
    n += 16u;
    v <<= 16;
  }
  if ((v & 0xFF000000u) == 0u) {
    n += 8u;
    v <<= 8;
  }
  if ((v & 0xF0000000u) == 0u) {
    n += 4u;
    v <<= 4;
  }
  if ((v & 0xC0000000u) == 0u) {
    n += 2u;
    v <<= 2;
  }
  if ((v & 0x80000000u) == 0u) {
    n += 1u;
  }
  return n;
}

}  // namespace emu

#ifdef SPARKPLUG_EMU_ENABLE_CLZ
static inline constexpr uint32_t __clz(uint32_t v) noexcept { return emu::clz(v); }
#endif

#endif
