// SPDX-License-Identifier: Apache-2.0
// What the ring kernel names from its own headers, on the emulator: check.py puts the functions without inline PTX behind this text, as they are in the engine.
#pragma once
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include <cuda_fp16.h>
#include <math.h>

#include "cuda_builtins.h"

// Block barriers of the kernel that all blocks of a launch have passed. A wait that has to look again passes two more.
inline uint64_t barriers = 0;
/* A block that falls behind: at one barrier in `pause_every` its thread 0 stays for `pause_length` turns, which it passes on at fences, and the block waits for
 * it at the next barrier. That changes no value. Which barriers is drawn from the seed, the block and how many it has passed. */
inline uint32_t pause_every = 0, pause_length = 0;
inline uint64_t pause_seed = 0, pauses = 0;
inline uint64_t hash(uint64_t i) {
  uint64_t x = i + 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline void fall_behind() {
  static thread_local uint32_t passed = 0;
  if (threadIdx.x || !pause_every || hash(pause_seed ^ (uint64_t(blockIdx.x) << 32 | passed++)) % pause_every) return;
  pauses++;
  for (uint32_t i = 0; i < 16 * pause_length; i++) emu::fence();  // a turn ends at one of 16
}
#undef __syncthreads
#define __syncthreads()                 \
  ([] {                                 \
    static char here;                   \
    if (threadIdx.x == 0) barriers++;   \
    emu::block_sync(&here);             \
    fall_behind();                      \
  }())

inline void mma_m16n8k16(float c[4], const uint32_t a[4], const uint32_t b[2]) { emu::mma_fp16(c, a, b); }
inline void cp_async4(void* dst, const void* src) { emu::copy_async(dst, src, 4); }
inline void cp_async4z(void* dst, const void* src, uint32_t n) {  // the first n bytes, and zeros behind them
  static const uint32_t zero = 0;
  if (n != 0 && n != 4) emu::stop("a cp.async of a part of a word");
  emu::copy_async(dst, n ? src : &zero, 4);
}
inline void cp_commit() { emu::copies_commit(); }
template <int N>
inline void cp_wait() { emu::copies_wait<N>(); }
inline void spk_pdl_entry() {}  // no grid is before this one
constexpr uint32_t SPK_EXPERT_RING_BYTES = 256;  // of the engine: the state has to fit in it
