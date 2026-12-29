// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <vector>
#include "kernel.h"

int main() {
  std::vector<uint8_t> from(4096), to(4096 * kTypes * kWays);
  given(from.data());
  uint8_t *a, *b;
  cudaMalloc(&a, from.size()), cudaMalloc(&b, to.size()), cudaMemset(b, 0, to.size());
  cudaMemcpy(a, from.data(), from.size(), cudaMemcpyHostToDevice);
  hints<<<kTypes * kWays, kLanes>>>(a, b);
  const cudaError_t e = cudaGetLastError(), f = cudaMemcpy(to.data(), b, to.size(), cudaMemcpyDeviceToHost);
  const uint64_t n = unlike(from.data(), to.data());
  printf("%s, %s: %u types, %u ways, %llu bytes unlike a plain copy\n", cudaGetErrorString(e), cudaGetErrorString(f), kTypes, kWays, (unsigned long long)n);
  return e || f || n;
}
