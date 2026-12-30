// SPDX-License-Identifier: Apache-2.0
// Kernels over __barrier_sync and __barrier_sync_count that keep the rules of PTX. nvcc compiles this for a GPU, and the host compiler for the emulator.
// Each round a thread writes its word, meets others, and reads the words of the warps it met. Blocks have four warps.
#pragma once
#include <stdint.h>

constexpr uint32_t kThreads = 128, kBlocks = 4, kShared = 4096;
extern __shared__ __align__(16) uint32_t smem[];

__device__ inline uint32_t mix(uint32_t h, uint32_t v) { return (h ^ v) * 0x01000193u + (h >> 15); }
/* The word of a thread in a round. */
__device__ inline uint32_t word(uint32_t round) { return mix(mix(blockIdx.x * 977 + 5, threadIdx.x), round); }
/* What the warps from `first` on have written, `warps` of them. */
__device__ inline uint32_t gather(uint32_t h, uint32_t first, uint32_t warps) {
  for (uint32_t i = 0; i < 32 * warps; ++i) h = mix(h, ((volatile uint32_t*)smem)[32 * first + i]);
  return h;
}
#define LANE (threadIdx.x % 32)
#define WARP (threadIdx.x / 32)
#define PUT(round) (((volatile uint32_t*)smem)[threadIdx.x] = word(round))
#define OUT out[blockIdx.x * kThreads + threadIdx.x]

/* All threads, at each of the 16 barriers in turn, three times. */
__global__ void full(uint32_t* out) {
  uint32_t h = 1;
  for (uint32_t r = 0; r < 48; ++r) {
    PUT(r);
    __barrier_sync(r % 16);
    h = gather(h, 0, 4);
    __barrier_sync((r * 7 + 3) % 16);
  }
  OUT = h;
}
/* The barrier is a value that all threads read from memory. */
__global__ void full_from_memory(uint32_t* out) {
  uint32_t h = 2;
  if (!threadIdx.x) smem[512] = blockIdx.x * 5 % 16;
  __barrier_sync(9);
  for (uint32_t r = 0; r < 8; ++r) {
    PUT(r);
    __barrier_sync(smem[512]);
    h = gather(h, 0, 4);
    __barrier_sync_count(smem[512], blockDim.x);
  }
  OUT = h;
}
/* __syncthreads() is barrier 0: warps at the one meet warps at the other. */
__global__ void with_syncthreads(uint32_t* out) {
  uint32_t h = 3;
  for (uint32_t r = 0; r < 8; ++r) {
    PUT(r);
    if (WARP == r % 4) __syncthreads();
    else __barrier_sync(0);
    h = gather(h, 0, 4);
    if (WARP % 2) __syncthreads();
    else __barrier_sync(0);
  }
  OUT = h;
}
/* Some warps give the number of all threads, and others none. A GB10 stops at it. */
__global__ void count_and_none(uint32_t* out) {
  PUT(0);
  if (WARP % 2) __barrier_sync_count(2, 128);
  else __barrier_sync(2);
  OUT = gather(1, 0, 4);
}
/* The same barrier at other places in the source: for other warps, and for lanes of one warp. */
__global__ void places(uint32_t* out) {
  uint32_t h = 4;
  for (uint32_t r = 0; r < 8; ++r) {
    PUT(r);
    if (WARP == 1) __barrier_sync(6);
    else if (LANE % 3 == r % 3) __barrier_sync(6);
    else __barrier_sync(6);
    h = gather(h, 0, 4);
    __barrier_sync(7);
  }
  OUT = h;
}
/* Two pairs of warps, each with a barrier of its own and another number of rounds. Then all. */
__global__ void pairs(uint32_t* out) {
  const uint32_t pair = WARP / 2;
  uint32_t h = 5 + pair;
  for (uint32_t r = 0; r < (pair ? 11u : 3u); ++r) {
    PUT(r);
    __barrier_sync_count(1 + pair, 64);
    h = gather(h, 2 * pair, 2);
    __barrier_sync_count(1 + pair, 64);
  }
  PUT(100);
  __barrier_sync(0);
  OUT = gather(h, 0, 4);
}
/* Three warps at one barrier, the fourth alone at another with as many threads as it has. */
__global__ void three_and_one(uint32_t* out) {
  const bool alone = WARP == 2;
  uint32_t h = 7;
  for (uint32_t r = 0; r < (alone ? 9u : 4u); ++r) {
    PUT(r);
    __barrier_sync_count(alone ? 4 : 15, alone ? 32 : 96);
    if (alone) h = gather(h, 2, 1);
    else h = gather(gather(h, 0, 2), 3, 1);
    __barrier_sync_count(alone ? 4 : 15, alone ? 32 : 96);
  }
  OUT = h;
}
/* One barrier for other pairs in turn, with a barrier of all between them, so that never two pairs are at it. */
__global__ void other_pairs(uint32_t* out) {
  uint32_t h = 8;
  for (uint32_t r = 0; r < 6; ++r) {
    const uint32_t a = r % 4, b = (r + 1 + r / 4) % 4;
    PUT(r);
    if (WARP == a || WARP == b) {
      __barrier_sync_count(5, 64);
      h = gather(gather(h, a, 1), b, 1);
      __barrier_sync_count(5, 64);
    }
    __barrier_sync(0);
  }
  OUT = h;
}
/* A chain: warp w meets warp w + 1 at barrier w, and hands on what it has. */
__global__ void chain(uint32_t* out) {
  volatile uint32_t* const slot = (volatile uint32_t*)smem + 256;
  uint32_t h = word(0);
  for (uint32_t r = 0; r < 5; ++r) {
    if (WARP > 0) {
      __barrier_sync_count(WARP - 1, 64);  // it is written
      h = mix(h, slot[threadIdx.x - 32]);
      __barrier_sync_count(8 + WARP - 1, 64);  // it is read
    }
    if (WARP < 3) {
      slot[threadIdx.x] = h;
      __barrier_sync_count(WARP, 64);
      __barrier_sync_count(8 + WARP, 64);
    }
  }
  OUT = h;
}
/* Threads that have ended are not waited for: first some lanes, then a whole warp. */
__global__ void some_leave(uint32_t* out) {
  uint32_t h = 9;
  for (uint32_t r = 0; r < 6; ++r) {
    PUT(r);
    __barrier_sync(3);
    h = gather(h, 0, 4);
    OUT = h;
    __barrier_sync(3);
    if (r == 1 && WARP == 0 && LANE % 5 == 0) return;
    if (r == 3 && WARP == 2) return;
  }
}

#define KERNELS(f) f(full) f(full_from_memory) f(with_syncthreads) f(places) f(pairs) f(three_and_one) f(other_pairs) f(chain) f(some_leave)
// Kernels that a GB10 refuses.
#define REFUSED(f) f(count_and_none)
