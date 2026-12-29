// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: the types and functions of CUDA's own headers. Nothing of the emulator is in this file.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include <vector>
#include "cases.h"

template <class Case> __global__ void kernel(const Input* in, Facts* facts, Answer* out, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) Case::facts(facts);
  if (i < n) Case::answer(in[i], out + i);
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
int main(int argc, char** argv) {
  const uint32_t n = argc > 1 ? atoi(argv[1]) : 4096;
  std::vector<Input> in(n);
  std::vector<Answer> out(n);
  for (uint32_t i = 0; i < n; ++i) in[i] = input(i);
  Input* din; Facts* dfacts; Answer* dout; Facts facts;
  ok(cudaMalloc(&din, n * sizeof *din)), ok(cudaMalloc(&dout, n * sizeof *dout)), ok(cudaMalloc(&dfacts, sizeof *dfacts));
  ok(cudaMemcpy(din, in.data(), n * sizeof *din, cudaMemcpyHostToDevice));
#define RUN(T)                                                                    \
  ok(cudaMemset(dout, 0xA5, n * sizeof *dout)), ok(cudaMemset(dfacts, 0xA5, sizeof *dfacts)); \
  kernel<Case_##T><<<(n + 255) / 256, 256>>>(din, dfacts, dout, n);               \
  ok(cudaGetLastError());                                                         \
  ok(cudaMemcpy(&facts, dfacts, sizeof facts, cudaMemcpyDeviceToHost));           \
  ok(cudaMemcpy(out.data(), dout, n * sizeof *dout, cudaMemcpyDeviceToHost));     \
  puts(#T), fwrite(&facts, sizeof facts, 1, stdout), fwrite(out.data(), sizeof *dout, n, stdout);
#define X(T, B, N, ALIGN) RUN(T)
  VECTORS
  RUN(dim3)
}
