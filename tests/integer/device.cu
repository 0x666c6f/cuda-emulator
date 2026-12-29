// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: nvcc's own functions over the same inputs. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include "calls.h"

__global__ void answer(const Input* in, uint64_t* out, uint32_t n, int f) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t a = in[i].a, b = in[i].b, c = in[i].c, d = in[i].d;
  const unsigned long long p = (unsigned long long)b << 32 | a, q = (unsigned long long)d << 32 | c;
  bool h = false, l = false;
  uint64_t r = 0;
  switch (f) {
#define CALL(f, e) case k##f: r = (e); break;
    CALLS
#undef CALL
  }
  out[i] = r;
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
static Input* device_in;
static uint64_t* device_out;
void device_answers(const Input* in, uint64_t* out, uint32_t n, int f) {
  if (!device_in) ok(cudaMalloc(&device_in, n * sizeof *in)), ok(cudaMalloc(&device_out, n * sizeof *out));
  if (f == 0) ok(cudaMemcpy(device_in, in, n * sizeof *in, cudaMemcpyHostToDevice));
  answer<<<(n + 255) / 256, 256>>>(device_in, device_out, n, f);
  ok(cudaGetLastError());
  ok(cudaMemcpy(out, device_out, n * sizeof *out, cudaMemcpyDeviceToHost));
}
