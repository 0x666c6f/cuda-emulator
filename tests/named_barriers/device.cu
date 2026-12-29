// SPDX-License-Identifier: Apache-2.0
// What a GPU gives: for each kernel its name and its words. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"

static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
// device NAME   one kernel: one that a GPU refuses ends the process
int main(int argc, char** argv) {
  static uint32_t host[kBlocks * kThreads];
  uint32_t* out;
  ok(cudaMalloc(&out, sizeof host));
#define RUN(kernel)                                          \
  if (argc == 2 && !strcmp(argv[1], #kernel)) {              \
  ok(cudaMemset(out, 0, sizeof host));                       \
  kernel<<<kBlocks, kThreads, kShared>>>(out);               \
  ok(cudaGetLastError());                                    \
  ok(cudaMemcpy(host, out, sizeof host, cudaMemcpyDeviceToHost)); \
  printf(#kernel);                                           \
  for (uint32_t v : host) printf(" %08x", v);                \
  printf("\n"); }
  KERNELS(RUN)
  REFUSED(RUN)
}
