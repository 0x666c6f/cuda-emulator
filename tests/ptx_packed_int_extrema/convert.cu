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

struct Row { uint64_t cols[12]; };
static_assert(sizeof(Row) == 96);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  const uint32_t a = uint32_t(uint16_t(i * 40503u + 17u)) << 16 | uint16_t(i);
  const uint32_t b = uint32_t(uint16_t(i * 16927u + 43981u)) << 16 | uint16_t((i << 8) | (i >> 8));
  uint32_t v0;
#ifdef MUTANT
  asm volatile("min.u8x4 %0,%1,%2;" : "=r"(v0) : "r"(a), "r"(b));
#else
  asm volatile("min.s8x4 %0,%1,%2;" : "=r"(v0) : "r"(a), "r"(b));
#endif
  out.cols[0] = v0;
  uint32_t v1;
  asm volatile("min.u8x4 %0,%1,%2;" : "=r"(v1) : "r"(a), "r"(b));
  out.cols[1] = v1;
  uint32_t v2;
  asm volatile("min.s16x2 %0,%1,%2;" : "=r"(v2) : "r"(a), "r"(b));
  out.cols[2] = v2;
  uint32_t v3;
  asm volatile("min.u16x2 %0,%1,%2;" : "=r"(v3) : "r"(a), "r"(b));
  out.cols[3] = v3;
  uint32_t v4;
  asm volatile("max.s8x4 %0,%1,%2;" : "=r"(v4) : "r"(a), "r"(b));
  out.cols[4] = v4;
  uint32_t v5;
  asm volatile("max.u8x4 %0,%1,%2;" : "=r"(v5) : "r"(a), "r"(b));
  out.cols[5] = v5;
  uint32_t v6;
  asm volatile("max.s16x2 %0,%1,%2;" : "=r"(v6) : "r"(a), "r"(b));
  out.cols[6] = v6;
  uint32_t v7;
  asm volatile("max.u16x2 %0,%1,%2;" : "=r"(v7) : "r"(a), "r"(b));
  out.cols[7] = v7;
  uint32_t v8;
  asm volatile("min.relu.s8x4 %0,%1,%2;" : "=r"(v8) : "r"(a), "r"(b));
  out.cols[8] = v8;
  uint32_t v9;
  asm volatile("min.relu.s16x2 %0,%1,%2;" : "=r"(v9) : "r"(a), "r"(b));
  out.cols[9] = v9;
  uint32_t v10;
  asm volatile("max.relu.s8x4 %0,%1,%2;" : "=r"(v10) : "r"(a), "r"(b));
  out.cols[10] = v10;
  uint32_t v11;
#ifdef MUTANT
  asm volatile("max.s16x2 %0,%1,%2;" : "=r"(v11) : "r"(a), "r"(b));
#else
  asm volatile("max.relu.s16x2 %0,%1,%2;" : "=r"(v11) : "r"(a), "r"(b));
#endif
  out.cols[11] = v11;
  return out;
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = convert(i);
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
  for (unsigned i = 0; i < rows; ++i) out[i] = convert(i);
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
