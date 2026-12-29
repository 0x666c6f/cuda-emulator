// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: nvcc's own functions over the same inputs. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include "calls.h"

template <int F>
__global__ void answer(const Input* in, uint64_t* words, uint64_t* out, uint32_t n, bool shared) {
  __shared__ uint64_t mine[256];
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t* const word = shared ? mine + threadIdx.x : words + i;
  *(volatile uint64_t*)word = in[i].word;
  if (shared) out[2 * i] = called(F, mine + threadIdx.x, in[i]);  // the two memories have instructions of their own
  else out[2 * i] = called(F, words + i, in[i]);
  out[2 * i + 1] = *(volatile uint64_t*)word;
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
static Input* device_in;
static uint64_t *device_words, *device_out;
template <int F>
static void start(uint32_t n, bool shared, int f) {
  if constexpr (F >= 0) {
    if (F == f) answer<F><<<(n + 255) / 256, 256>>>(device_in, device_words, device_out, n, shared);
    else start<F - 1>(n, shared, f);
  }
}
#undef CALL
#define CALL(name, T, e) +1
constexpr int kFunctions = 0 CALLS;
#undef CALL
void device_answers(const Input* in, uint64_t* out, uint32_t n, int f, bool shared) {
  if (!device_in) {
    ok(cudaMalloc(&device_in, n * sizeof *in)), ok(cudaMalloc(&device_words, n * 8ull)), ok(cudaMalloc(&device_out, n * 16ull));
    ok(cudaMemcpy(device_in, in, n * sizeof *in, cudaMemcpyHostToDevice));
  }
  start<kFunctions - 1>(n, shared, f);
  ok(cudaGetLastError());
  ok(cudaMemcpy(out, device_out, n * 16ull, cudaMemcpyDeviceToHost));
}
