// SPDX-License-Identifier: Apache-2.0
// Captures GB10 answers for tests/libcudacxx_memcpy_async/gb10_cases.h.
// Build: /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_121a tests/libcudacxx_memcpy_async/device.cu -o ma_gpu
#include "gb10_cases.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void capture_kernel(uint8_t* g_src, memcpy_async_gb10::GuardedBuf* g_dst, uint64_t* out) {
  if (blockIdx.x == 0) {
    memcpy_async_gb10::run_all_block32(g_src, g_dst, out);
  }
}

int main() {
  uint8_t* d_src = nullptr;
  memcpy_async_gb10::GuardedBuf* d_dst = nullptr;
  uint64_t* d_out = nullptr;
  if (cudaMalloc(&d_src, 256) != cudaSuccess) return 1;
  if (cudaMalloc(&d_dst, sizeof(memcpy_async_gb10::GuardedBuf)) != cudaSuccess) return 2;
  if (cudaMalloc(&d_out, memcpy_async_gb10::kTotalWords * sizeof(uint64_t)) != cudaSuccess) return 3;

  capture_kernel<<<1, 32>>>(d_src, d_dst, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;

  uint64_t host[memcpy_async_gb10::kTotalWords];
  if (cudaMemcpy(host, d_out, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
  cudaFree(d_src);
  cudaFree(d_dst);
  cudaFree(d_out);

  uint32_t offset = 0;
  for (uint32_t c = 0; c < memcpy_async_gb10::kNumCases; ++c) {
    printf("%s %u\n", memcpy_async_gb10::kCases[c].name, memcpy_async_gb10::kCases[c].count);
    fwrite(host + offset, sizeof(uint64_t), memcpy_async_gb10::kCases[c].count, stdout);
    offset += memcpy_async_gb10::kCases[c].count;
  }
  return 0;
}
