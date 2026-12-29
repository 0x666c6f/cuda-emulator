// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: the functions of CUDA's cuda_fp16.h over the same inputs. Nothing of the emulator is in this file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "calls.h"

template <class T> __device__ uint64_t word(T v) {
  uint64_t r = 0;
  memcpy(&r, &v, sizeof v);
  return r;
}
__device__ half2 pair(const uint16_t* h) { return __halves2half2(__ushort_as_half(h[0]), __ushort_as_half(h[1])); }
__global__ void answer(const Input* in, uint64_t* out, uint32_t n, int f) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const half2 A = pair(in[i].h), B = pair(in[i].h + 2), C = pair(in[i].h + 4);
  const half a = __ushort_as_half(in[i].h[0]), b = __ushort_as_half(in[i].h[2]), c = __ushort_as_half(in[i].h[4]);
  const float s = __uint_as_float(in[i].s[0]), t = __uint_as_float(in[i].s[1]);
  const double d = __longlong_as_double(in[i].d);
  const uint64_t p = in[i].p;
  switch (f) {
#define X(f, a) case k_##f: out[i] = word(f a); break;
    CALLS
  }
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
