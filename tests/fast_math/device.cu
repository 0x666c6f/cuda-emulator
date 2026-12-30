// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: nvcc's own functions over the same inputs. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "calls.h"

__global__ void run(uint32_t* out, uint32_t from, int f, bool all) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const Words in = all ? every(from + i, f) : sample(from + i, f);
  const float x = __uint_as_float(in.x), y = __uint_as_float(in.y), z = __uint_as_float(in.z), w = __uint_as_float(in.w);
  const int n = in.n;
  float s = 0, c = 0, v = 0;
  int k = 0, at = 0;
  (void)y, (void)z, (void)w, (void)n, (void)s, (void)c, (void)k;
#define X(name, e) if (f == at++) v = e;
  FUNCTIONS(X)
#undef X
  out[i] = __float_as_uint(v);
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
void answers(uint32_t* out, uint32_t from, uint32_t count, int f, bool all) {
  static uint32_t* device;
  if (!device) ok(cudaMalloc(&device, count * sizeof *out));
  run<<<count / 256, 256>>>(device, from, f, all);
  ok(cudaGetLastError());
  ok(cudaMemcpy(out, device, count * sizeof *out, cudaMemcpyDeviceToHost));
}
