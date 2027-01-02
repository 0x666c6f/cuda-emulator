// SPDX-License-Identifier: Apache-2.0
// mma.sp and block-scaled mma.sync with their selectors written as PTX constant expressions (cases.h). One source for nvcc
// and for the emulator. Each case prints one digest of the 32 lanes' results; spellings of one value must agree.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#ifdef CUDA_EMU_NVCC
static char shared_memory[65536];
#define LAUNCH(kernel, grid, block, ...) emu::shared_region(shared_memory, sizeof shared_memory), emu::run_grid(dim3(grid), dim3(block), 0, [=] { kernel(__VA_ARGS__); })
#else
#define LAUNCH(kernel, grid, block, ...) kernel<<<grid, block>>>(__VA_ARGS__)
#endif
#include "cases.h"

__host__ __device__ inline unsigned mix(unsigned x) {
  x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
  return x;
}
// f16 of small magnitude: sign, exponent 11..17, any fraction
__device__ inline unsigned halves(unsigned x) {
  const unsigned lo = (x & 0x83ffu) | ((11u + (x >> 10) % 7u) << 10), y = x >> 16;
  return lo | (((y & 0x83ffu) | ((11u + (y >> 10) % 7u) << 10)) << 16);
}
// e4m3 bytes without NaN
__device__ inline unsigned bytes(unsigned x) {
  unsigned r = 0;
  for (int i = 0; i < 4; i++) {
    unsigned b = x >> 8 * i & 0xffu;
    if ((b & 0x7fu) == 0x7fu) b ^= 1u;
    r |= b << 8 * i;
  }
  return r;
}

__global__ void run(int c, bool half, unsigned* out) {
  const unsigned t = threadIdx.x;
  unsigned a[4], b[4], ah[4], bh[4];
  for (int i = 0; i < 4; i++) a[i] = bytes(mix(t * 8 + i + 1)), b[i] = bytes(mix(t * 8 + i + 101)), ah[i] = halves(mix(t * 8 + i + 1)), bh[i] = halves(mix(t * 8 + i + 101));
  float x[4] = {0.25f * (t % 5), -0.5f, 1.0f / (1 + t), 3.0f};
  static const unsigned kNibbles[6] = {0x4u, 0x8u, 0xcu, 0x9u, 0xdu, 0xeu};  // index pairs (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
  unsigned e = 0;
  for (int i = 0; i < 8; i++) e |= kNibbles[mix(t * 16 + i + 7) % 6] << 4 * i;
  const unsigned sa = 0x7a7c7e80u + (mix(t + 55) & 0x03030303u), sb = 0x7b7d7f81u + (mix(t + 77) & 0x03030303u);
  float d[4];
  product(c, d, half ? ah : a, half ? bh : b, x, e, sa, sb);
  for (int i = 0; i < 4; i++) memcpy(out + 4 * t + i, d + i, 4);
}

int main() {
  unsigned* d;
  cudaMalloc(&d, 128 * sizeof(unsigned));
  for (int c = 0; c < kCases; c++) {
    cudaMemset(d, 0, 128 * sizeof(unsigned));
    LAUNCH(run, 1, 32, c, kNames[c][0] == 's', d);
    const int err = cudaDeviceSynchronize();
    unsigned h[128];
    cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
    unsigned long long f = 1469598103934665603ull;
    for (unsigned w : h) for (int i = 0; i < 4; i++) f = (f ^ (w >> 8 * i & 0xffu)) * 1099511628211ull;
    printf("%s: %d %016llx\n", kNames[c], err, f);
  }
}
