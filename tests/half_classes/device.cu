// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: the classes of CUDA's cuda_fp16.h and cuda_bf16.h. Nothing of the emulator is in this file.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include <vector>
#include "calls.h"

__global__ void kernel(const Input* in, uint64_t* out, uint32_t n, int f) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = answer(f, in[i]);
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
#define C(f, e) #f,
static const char* const kNames[] = {CASES};
#undef C
int main(int argc, char** argv) {
  const uint32_t n = argc > 1 ? atoi(argv[1]) : 65536;
  std::vector<Input> in(n);
  std::vector<uint64_t> out(n);
  for (uint32_t i = 0; i < n; ++i) in[i] = input(i);
  Input* din;
  uint64_t* dout;
  ok(cudaMalloc(&din, n * sizeof *din)), ok(cudaMalloc(&dout, n * sizeof *dout));
  ok(cudaMemcpy(din, in.data(), n * sizeof *din, cudaMemcpyHostToDevice));
  for (int f = 0; f < kCases; ++f) {
    kernel<<<(n + 255) / 256, 256>>>(din, dout, n, f);
    ok(cudaGetLastError());
    ok(cudaMemcpy(out.data(), dout, n * sizeof *dout, cudaMemcpyDeviceToHost));
    printf("%s\n", kNames[f]);
    fwrite(out.data(), 8, n, stdout);
  }
}
