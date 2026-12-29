// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: nvcc's own functions over the same inputs. Nothing of the emulator is in this file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include "calls.h"

__global__ void answer(const Input* in, uint64_t* out, uint32_t n, int f) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // Numbers come from memory and go there as they are, so that no function under test is on the way of another.
  const float *s = (const float*)in[i].s, x = s[0], y = s[1], z = s[2];
  const double *d = (const double*)in[i].d, u = d[0], v = d[1], w = d[2];
  const uint64_t p = in[i].p, in_d0 = word64(in[i].d[0], p);
  const double q = *(const double*)&in_d0;
  const uint32_t in_s0 = in[i].s[0], in_s3 = in[i].s[3];
  uint64_t r = 0;
  switch (f) {
#define S(f, a) case k##f: *(float*)&r = f a; break;
#define D(f, a) case k##f: *(double*)&r = f a; break;
#define I(f, a) case k##f: r = (uint32_t)f a; break;
#define L(f, a) case k##f: r = (uint64_t)f a; break;
    CALLS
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
