// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: the functions of CUDA's cuda_fp16.h, or with TEST_BF16 defined of its cuda_bf16.h, over the same inputs. Nothing of the emulator is in this file.
#include <cuda_bf16.h>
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
#ifdef TEST_BF16
typedef __nv_bfloat16 One;
typedef __nv_bfloat162 Two;
__device__ One one(uint16_t w) { return __ushort_as_bfloat16(w); }
__device__ Two pair(const uint16_t* h) { return __halves2bfloat162(one(h[0]), one(h[1])); }
#else
typedef half One;
typedef half2 Two;
__device__ One one(uint16_t w) { return __ushort_as_half(w); }
__device__ Two pair(const uint16_t* h) { return __halves2half2(one(h[0]), one(h[1])); }
#endif
__global__ void answer(const Input* in, uint64_t* out, uint32_t n, int f) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Two A = pair(in[i].h), B = pair(in[i].h + 2), C = pair(in[i].h + 4);
  const One a = one(in[i].h[0]), b = one(in[i].h[2]), c = one(in[i].h[4]);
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
