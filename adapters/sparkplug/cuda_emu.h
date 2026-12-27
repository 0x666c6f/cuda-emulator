#ifndef SPARKPLUG_CUDA_SIM_SPARKPLUG_ADAPTER_H
#define SPARKPLUG_CUDA_SIM_SPARKPLUG_ADAPTER_H

/* API 2. Compile the consumer header before substituting the launch and device builtins. */
#include "../../emu/ptx_traps.h"

#define fmaf __fmaf_rn /* the same instruction to nvcc, and whatever the C library has here */
#include "common.cuh"

#include "../../emu/cuda_builtins.h"

namespace emu {

template <class... K, class... A>
void launch(SpkRt*, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  run_grid(grid, block, smem, [&] { kernel(args...); });
}

/* A runtime for launchers: `sms` SMs, nothing of CUDA. Never freed: a test's process is short. */
SpkRt* runtime(int sms);

}  // namespace emu

/* common.cuh defines these as PTX; every call below this line is the emulated one. */
namespace emu {
/* The public packing helpers put the first argument in the low half. pack_bf16
 * uses the scalar conversion for a NaN in either lane, retaining its payload.
 * Leave raw pack_bf16_finite and the approximate math instructions trapped. */
inline uint32_t pack_half_pair(float lo, float hi) { return f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16); }
inline uint32_t pack_bfloat_pair(float lo, float hi) { return f32_to_bf16(lo) | ((uint32_t)f32_to_bf16(hi) << 16); }
}  // namespace emu
#define pack_f16 emu::pack_half_pair
#define pack_bf16 emu::pack_bfloat_pair
#define cp_async16(dst, src) emu::copy_async((dst), (src), 16u)
#define cp_async4(dst, src) emu::copy_async((dst), (src), 4u)
#define cp_commit emu::copies_commit
#define cp_wait emu::copies_wait
#define mma_m16n8k16 emu::mma_fp16
#define spk_pdl_entry() ((void)0)
#define spk_pdl_wait() ((void)0)
#define spk_pdl_trigger() ((void)0)
#define spk_prefetch_l2(...) ((void)0)
#ifdef SPARKPLUG_EMU_SYNC_STREAM
#include "sync_stream.h" /* the consumer's SPK_CUDA and spk_launch stay */
#else
#define spk_launch emu::launch
#undef SPK_CUDA
#define SPK_CUDA(rt, call) ((void)0)
#endif

#endif
