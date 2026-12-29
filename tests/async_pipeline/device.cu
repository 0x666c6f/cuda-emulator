// SPDX-License-Identifier: Apache-2.0
// The answers of a GPU, by the toolkit's own headers. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <stdio.h>
#include <stdlib.h>
#include "kernels.h"

static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
template <class T>
struct Buffer {
  T* d;
  size_t n;
  Buffer(size_t n, const T* from = nullptr) : n(n) {
    ok(cudaMalloc(&d, n * sizeof(T)));
    if (from) ok(cudaMemcpy(d, from, n * sizeof(T), cudaMemcpyHostToDevice));
    else ok(cudaMemset(d, 0, n * sizeof(T)));
  }
  void get(T* to) { ok(cudaMemcpy(to, d, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};
#define LAUNCH(kernel, blocks, threads, bytes, ...) kernel<<<blocks, threads, bytes>>>(__VA_ARGS__), ok(cudaGetLastError())
#include "answers.h"
