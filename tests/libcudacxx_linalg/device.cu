// SPDX-License-Identifier: Apache-2.0
// Captures GB10 answers for tests/libcudacxx_linalg/cases.h.
// Build: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_121a tests/libcudacxx_linalg/device.cu -o linalg_gpu
#include "cases.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void capture_kernel(uint64_t* out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    linalg_cases::run_all(out);
  }
}

int main() {
  uint64_t* d_out = nullptr;
  if (cudaMalloc(&d_out, linalg_cases::kTotalWords * sizeof(uint64_t)) != cudaSuccess) return 1;
  capture_kernel<<<1, 32>>>(d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 2;

  uint64_t host[linalg_cases::kTotalWords];
  if (cudaMemcpy(host, d_out, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
  cudaFree(d_out);

  uint32_t offset = 0;
  for (uint32_t c = 0; c < linalg_cases::kNumCases; ++c) {
    printf("%s %u\n", linalg_cases::kCases[c].name, linalg_cases::kCases[c].count);
    fwrite(host + offset, sizeof(uint64_t), linalg_cases::kCases[c].count, stdout);
    offset += linalg_cases::kCases[c].count;
  }
  return 0;
}
