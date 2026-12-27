// SPDX-License-Identifier: Apache-2.0
// The unchanged k07_ring.cu on the CPU emulator. check.cpp calls it through spk_k_w25_prefill of k06_experts.cu.
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include <cuda_emu.h>  // the adapter's

#include "launch_ex.h"

namespace {
alignas(128) thread_local uint32_t smem[32768];  // the kernel's `extern __shared__` array
thread_local uint32_t idle = 0;                  // barriers since a count last went up

// Blocks run one after another, so nobody else can end a wait. Without this a missing count would hang the test.
// An item passes fewer than 100 barriers between two counts.
void barrier_seen() {
  if (threadIdx.x == 0 && ++idle > 1000) emu::stop("a wait that nothing ends");
}

// A fence orders nothing here: one host thread runs the grid.
inline void __threadfence() {}

#ifndef K07_RAW_PTX
void copy4_or_zero(void* dst, const void* src, uint32_t bytes) {
  static const uint32_t zero = 0;
  if (bytes != 0 && bytes != 4) emu::stop("cp_async4z with part of a word");
  emu::copy_async(dst, bytes ? src : &zero, 4);
}

// The file's one asm statement is the copy in cp_weights. Any other text stops where it runs.
void weight_copy(const char* text, void* dst, const void* src) {
  if (strcmp(text, "\"cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\" ::\"r\"((uint32_t)__cvta_generic_to_shared(dst)), "
                   "\"l\"(src), \"l\"(spk_l2_policy_evict_first())"))
    emu::no_instruction();
  emu::copy_async(dst, src, 16);
}
#endif

// common.cuh's own spk_launch, with the emulator told which shared array the kernel has.
#undef spk_launch
template <class... K, class... A>
void ring_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  idle = 0;
  emu::shared_region(smem, sizeof smem);
  spk_launch(rt, kernel, grid, block, bytes, args...);
}
}  // namespace
#define spk_launch ring_launch
#define atomicAdd(word, by) (idle = 0, atomicAdd((word), (by)))
#undef __syncthreads
#define __syncthreads()       \
  (barrier_seen(), [] {       \
    static char here;         \
    emu::block_sync(&here);   \
  }())

// k07_ring.cu includes this too. First, so that the two lines below reach the ring's own text only.
#include "k06_experts.cuh"
#ifndef K07_RAW_PTX
#define cp_async4z copy4_or_zero
#undef volatile
#define volatile(...) ("" : : "r"((weight_copy(#__VA_ARGS__, dst, src), 0)))
#endif
#include K07_SOURCE
