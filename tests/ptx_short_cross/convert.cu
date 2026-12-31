// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

struct Row { uint32_t cols[8]; };
static_assert(sizeof(Row) == 32);
constexpr unsigned rows = 65536;

__device__ Row expand(unsigned i) {
  Row out{};
  const uint16_t word = uint16_t(i);
  uint16_t v0;
#ifdef MUTANT
  asm volatile("cvt.rz.bf16.f16 %0,%1;" : "=h"(v0) : "h"(word));
#else
  asm volatile("cvt.rn.bf16.f16 %0,%1;" : "=h"(v0) : "h"(word));
#endif
  out.cols[0] = v0;
  uint16_t v1;
  asm volatile("cvt.rz.bf16.f16 %0,%1;" : "=h"(v1) : "h"(word));
  out.cols[1] = v1;
  uint16_t v2;
  asm volatile("cvt.rm.bf16.f16 %0,%1;" : "=h"(v2) : "h"(word));
  out.cols[2] = v2;
  uint16_t v3;
  asm volatile("cvt.rp.bf16.f16 %0,%1;" : "=h"(v3) : "h"(word));
  out.cols[3] = v3;
  uint16_t v4;
  asm volatile("cvt.rn.f16.bf16 %0,%1;" : "=h"(v4) : "h"(word));
  out.cols[4] = v4;
  uint16_t v5;
  asm volatile("cvt.rz.f16.bf16 %0,%1;" : "=h"(v5) : "h"(word));
  out.cols[5] = v5;
  uint16_t v6;
  asm volatile("cvt.rm.f16.bf16 %0,%1;" : "=h"(v6) : "h"(word));
  out.cols[6] = v6;
  uint16_t v7;
#ifdef MUTANT
  asm volatile("cvt.rz.f16.bf16 %0,%1;" : "=h"(v7) : "h"(word));
#else
  asm volatile("cvt.rp.f16.bf16 %0,%1;" : "=h"(v7) : "h"(word));
#endif
  out.cols[7] = v7;
  return out;
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = expand(i);
}

static void check(cudaError_t result) {
  if (result != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(2);
  }
}
#endif

int main() {
  std::vector<Row> out(rows);
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  printf("%s sm_%d%d runtime %d\n", property.name, property.major, property.minor, CUDART_VERSION);
  if (!strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 4;
  Row* device;
  check(cudaMalloc(&device, out.size() * sizeof(Row)));
  panel<<<rows / 128, 128>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), device, out.size() * sizeof(Row), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  for (unsigned i = 0; i < rows; ++i) out[i] = expand(i);
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
