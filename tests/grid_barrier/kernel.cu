// SPDX-License-Identifier: Apache-2.0
// Blocks of one grid that read each other's words behind the barrier. The same file for nvcc and for the emulator.
#include "grid.h"
#ifndef WITHOUT
#define WITHOUT 0  // controls: 1 leaves out the first barrier of a round, 2 the second, 3 waits only behind the read
#endif

__device__ __forceinline__ uint32_t mix(uint32_t x) {
  x = (x ^ (x >> 15)) * 0x2C1B3C6Du;
  x = (x ^ (x >> 12)) * 0x297A2D39u;
  return x ^ (x >> 15);
}

// Each round has two generations of the barrier: write, meet, read a thread of the next block, meet, and write the same words again.
__global__ void rounds(volatile uint32_t* words, uint32_t* out, uint32_t n) {
  const auto grid = this_grid();
  const uint32_t t = threadIdx.x, threads = blockDim.x, blocks = gridDim.x * gridDim.y * gridDim.z;
  const uint32_t block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z), me = block * threads + t;
  uint32_t x = mix(me + 1);
  for (uint32_t r = 0; r < n; ++r) {
    words[me] = x;
    if (WITHOUT != 1) grid.sync();
    x = mix(x + words[(block + 1) % blocks * threads + (t * 5 + r) % threads]);
    if (WITHOUT != 2) grid.sync();
  }
  out[me] = x;
  out[blocks * threads + me] = grid.is_valid();
}

// In two parts, with work of the thread between them. Blocks and rounds have different amounts of it.
__global__ void parts(volatile uint32_t* words, uint32_t* out, uint32_t n) {
  const auto grid = this_grid();
  const uint32_t t = threadIdx.x, threads = blockDim.x, blocks = gridDim.x * gridDim.y * gridDim.z;
  const uint32_t block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z), me = block * threads + t;
  uint32_t x = mix(me + 7), own = 0;
  for (uint32_t r = 0; r < n; ++r) {
    words[me] = x;
    auto token = grid.barrier_arrive();
    for (uint32_t k = 0; k < (block * 3 + r) % 7; ++k) own = mix(own + k + me), __syncthreads();
    if (WITHOUT == 3) x += words[(block + blocks - 1) % blocks * threads + t];
    grid.barrier_wait(static_cast<decltype(token)&&>(token));
    if (WITHOUT != 3) x += words[(block + blocks - 1) % blocks * threads + t];
    x = mix(x ^ own);
    grid.sync();
  }
  out[me] = x;
  out[blocks * threads + me] = grid.is_valid();
}
