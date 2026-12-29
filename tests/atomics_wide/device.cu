// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: nvcc's own functions over the same inputs. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include "calls.h"

template <int F>
__global__ void answer(const Input* in, Words* words, Answer* out, uint32_t n, bool shared) {
  __shared__ Words mine[256];
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Answer a;
  if constexpr (!in_shared(F)) shared = false;
  if (shared) {  // the two memories have instructions of their own
    mine[threadIdx.x] = in[i].word;
    __syncthreads();
    if constexpr (in_shared(F)) a.before = called(F, mine + threadIdx.x, in[i]);
    __syncthreads();
    a.behind = mine[threadIdx.x];
  } else {
    words[i] = in[i].word;
    __threadfence();
    a.before = called(F, words + i, in[i]);
    __threadfence();
    a.behind = words[i];
  }
  out[i] = a;
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
static Input* device_in;
static Words* device_words;
static Answer* device_out;
template <int F>
static void start(uint32_t n, bool shared, int f) {
  if constexpr (F >= 0) {
    if (F == f) answer<F><<<n / 256, 256>>>(device_in, device_words, device_out, n, shared);
    else start<F - 1>(n, shared, f);
  }
}
#undef CALL
#define CALL(name, T, e) +1
constexpr int kFunctions = 0 CALLS;
#undef CALL
// n is a multiple of 256.
void device_answers(const Input* in, Answer* out, uint32_t n, int f, bool shared, bool same_inputs) {
  if (!device_in) ok(cudaMalloc(&device_in, n * sizeof *in)), ok(cudaMalloc(&device_words, n * sizeof(Words))), ok(cudaMalloc(&device_out, n * sizeof *out));
  if (!same_inputs) ok(cudaMemcpy(device_in, in, n * sizeof *in, cudaMemcpyHostToDevice));
  start<kFunctions - 1>(n, shared, f);
  ok(cudaGetLastError());
  ok(cudaMemcpy(out, device_out, n * sizeof *out, cudaMemcpyDeviceToHost));
}
