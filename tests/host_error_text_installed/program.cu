// SPDX-License-Identifier: Apache-2.0
// The host-side cudaGetErrorName and cudaGetErrorString for every value of enum cudaError in CUDA 13.5 and for values it does not declare,
// and which error cudaGetLastError keeps when calls fail one after another. nvcc -std=c++17 -arch=sm_121a program.cu
#include <cuda_runtime.h>
#include <cstdio>
#include "codes.h"

static void text(const char* kind, int code) {
  const char* name = cudaGetErrorName(cudaError_t(code));
  const char* string = cudaGetErrorString(cudaError_t(code));
  printf("%s %d\t%s\t%s\n", kind, code, name ? name : "(null)", string ? string : "(null)");
}
__global__ void empty() {}

int main() {
  cudaFree(nullptr);
  for (int code : declared) text("declared", code);
  for (int code : undeclared) text("undeclared", code);
  printf("last after text %d\n", int(cudaGetLastError()));
  void* p = nullptr;
  // two failures in a row: which one stays
  cudaMalloc(&p, size_t(1) << 62);                       // 2
  empty<<<1, 1025>>>();                                   // 9
  printf("two failures: peek %d last %d then %d\n", int(cudaPeekAtLastError()), int(cudaGetLastError()), int(cudaGetLastError()));
  empty<<<1, 1025>>>();
  cudaMalloc(&p, size_t(1) << 62);
  printf("in the other order: peek %d last %d then %d\n", int(cudaPeekAtLastError()), int(cudaGetLastError()), int(cudaGetLastError()));
  empty<<<1, 1025>>>();
  const int ok = int(cudaMalloc(&p, 64));
  printf("failure then success %d: peek %d last %d then %d\n", ok, int(cudaPeekAtLastError()), int(cudaGetLastError()), int(cudaGetLastError()));
  cudaFree(p);
  empty<<<1, 1025>>>();
  const int name_only = cudaGetErrorName(cudaErrorInvalidValue)[0];
  printf("failure then text %d: last %d\n", name_only, int(cudaGetLastError()));
}
