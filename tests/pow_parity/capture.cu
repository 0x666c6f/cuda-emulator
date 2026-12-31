// SPDX-License-Identifier: Apache-2.0
// The GPU's powf for pairs of words from the standard input. Nothing of the emulator is in this file, and a pair without an answer is an error.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
__global__ void run(uint32_t* r, const uint32_t* x, const uint32_t* y, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) r[i] = __float_as_uint(powf(__uint_as_float(x[i]), __uint_as_float(y[i]))); }
int main() {
  static uint32_t x[4096], y[4096], r[4096]; int n = 0; while (n < 4096 && scanf("%x %x", x + n, y + n) == 2) ++n;
  uint32_t *a, *b, *c; cudaMalloc(&a, sizeof x); cudaMalloc(&b, sizeof y); cudaMalloc(&c, sizeof r); cudaMemcpy(a, x, sizeof x, cudaMemcpyHostToDevice); cudaMemcpy(b, y, sizeof y, cudaMemcpyHostToDevice); cudaMemset(c, 0xAB, sizeof r);
  run<<<(n + 255) / 256, 256>>>(c, a, b, n); if (cudaMemcpy(r, c, sizeof r, cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
  for (int i = 0; i < n; ++i) if (r[i] == 0xABABABABu) return 4; else printf("%08X %08X %08X\n", x[i], y[i], r[i]);
}
