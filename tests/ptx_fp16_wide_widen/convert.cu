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
  const uint32_t input = (uint32_t(uint16_t(i * 40503u + 17u)) << 16) | i;
  const uint64_t wide = (uint64_t(i * 0x9e3779b9u) << 32) | input;
#ifdef MUTANT
  const uint64_t wrong = wide >> 16;
#endif
  float v0;
  asm volatile("cvt.f32.f16 %0,%1;" : "=f"(v0) : "r"(input));
  uint32_t b0;
  memcpy(&b0, &v0, sizeof(v0));
  out.cols[0] = b0;
  float v1;
#ifdef MUTANT
  asm volatile("cvt.f32.f16 %0,%1;" : "=f"(v1) : "r"(input));
#else
  asm volatile("cvt.sat.f32.f16 %0,%1;" : "=f"(v1) : "r"(input));
#endif
  uint32_t b1;
  memcpy(&b1, &v1, sizeof(v1));
  out.cols[1] = b1;
  float v2;
  asm volatile("cvt.ftz.f32.f16 %0,%1;" : "=f"(v2) : "r"(input));
  uint32_t b2;
  memcpy(&b2, &v2, sizeof(v2));
  out.cols[2] = b2;
  float v3;
  asm volatile("cvt.ftz.sat.f32.f16 %0,%1;" : "=f"(v3) : "r"(input));
  uint32_t b3;
  memcpy(&b3, &v3, sizeof(v3));
  out.cols[3] = b3;
  double v4;
  asm volatile("cvt.f64.f16 %0,%1;" : "=d"(v4) : "r"(input));
  memcpy(&out.cols[4], &v4, sizeof(v4));
  double v5;
  asm volatile("cvt.sat.f64.f16 %0,%1;" : "=d"(v5) : "r"(input));
  memcpy(&out.cols[5], &v5, sizeof(v5));
  float v6;
  asm volatile("cvt.f32.f16 %0,%1;" : "=f"(v6) : "l"(wide));
  uint32_t b6;
  memcpy(&b6, &v6, sizeof(v6));
  out.cols[6] = b6;
  float v7;
  asm volatile("cvt.sat.f32.f16 %0,%1;" : "=f"(v7) : "l"(wide));
  uint32_t b7;
  memcpy(&b7, &v7, sizeof(v7));
  out.cols[7] = b7;
  float v8;
  asm volatile("cvt.ftz.f32.f16 %0,%1;" : "=f"(v8) : "l"(wide));
  uint32_t b8;
  memcpy(&b8, &v8, sizeof(v8));
  out.cols[8] = b8;
  float v9;
  asm volatile("cvt.ftz.sat.f32.f16 %0,%1;" : "=f"(v9) : "l"(wide));
  uint32_t b9;
  memcpy(&b9, &v9, sizeof(v9));
  out.cols[9] = b9;
  double v10;
#ifdef MUTANT
  asm volatile("cvt.f64.f16 %0,%1;" : "=d"(v10) : "l"(wrong));
#else
  asm volatile("cvt.f64.f16 %0,%1;" : "=d"(v10) : "l"(wide));
#endif
  memcpy(&out.cols[10], &v10, sizeof(v10));
  double v11;
  asm volatile("cvt.sat.f64.f16 %0,%1;" : "=d"(v11) : "l"(wide));
  memcpy(&out.cols[11], &v11, sizeof(v11));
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
