// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: nvcc's own functions over the same inputs. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include "calls.h"

__global__ void run(uint32_t* out, uint32_t from, int f, bool all, int two) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const Words in = all ? every(from + i, f == two) : sample(from + i, f == two);
  const float x = __uint_as_float(in.x), y = __uint_as_float(in.y);
  float s = 0, c = 0, v = 0;
  int k = 0;
#define X(name, e) if (f == k++) v = e;
  FUNCTIONS(X)
#undef X
  out[i] = __float_as_uint(v);
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
void answers(uint32_t* out, uint32_t from, uint32_t count, int f, bool all) {
  static uint32_t* device;
#define X(name, e) +1
  const int two = FUNCTIONS(X) - 1;
#undef X
  if (!device) ok(cudaMalloc(&device, count * sizeof *out));
  run<<<count / 256, 256>>>(device, from, f, all, two);
  ok(cudaGetLastError());
  ok(cudaMemcpy(out, device, count * sizeof *out, cudaMemcpyDeviceToHost));
}
