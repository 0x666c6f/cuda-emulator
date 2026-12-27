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

#endif
