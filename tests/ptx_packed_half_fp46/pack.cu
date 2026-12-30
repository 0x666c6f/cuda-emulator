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

struct Row { uint32_t cols[12]; };
static_assert(sizeof(Row) == 48);
constexpr unsigned rows = 65536;

__device__ Row pack(unsigned i) {
  Row out{};
  const uint32_t x = (((i * 40503u + 197u) & 65535u) << 16) | i;
#ifdef MUTANT
  const uint32_t swapped = (x << 16) | (x >> 16);
#endif
  uint16_t a0;
  asm volatile("{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f16x2 v,%1; mov.b16 %0,{v,v}; }" : "=h"(a0) : "r"(x));
  out.cols[0] = uint8_t(a0);
  uint16_t a1;
  asm volatile("{ .reg .b8 v; cvt.rn.satfinite.relu.e2m1x2.f16x2 v,%1; mov.b16 %0,{v,v}; }" : "=h"(a1) : "r"(x));
  out.cols[1] = uint8_t(a1);
#ifdef MUTANT
  uint16_t a2;
  asm volatile("cvt.rn.satfinite.e2m3x2.f16x2 %0,%1;" : "=h"(a2) : "r"(swapped));
  out.cols[2] = a2;
#else
  uint16_t a2;
  asm volatile("cvt.rn.satfinite.e2m3x2.f16x2 %0,%1;" : "=h"(a2) : "r"(x));
  out.cols[2] = a2;
#endif
  uint16_t a3;
  asm volatile("cvt.rn.satfinite.relu.e2m3x2.f16x2 %0,%1;" : "=h"(a3) : "r"(x));
  out.cols[3] = a3;
  uint16_t a4;
  asm volatile("cvt.rn.satfinite.e3m2x2.f16x2 %0,%1;" : "=h"(a4) : "r"(x));
  out.cols[4] = a4;
  uint16_t a5;
  asm volatile("cvt.rn.satfinite.relu.e3m2x2.f16x2 %0,%1;" : "=h"(a5) : "r"(x));
  out.cols[5] = a5;
  uint16_t a6;
  asm volatile("{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.bf16x2 v,%1; mov.b16 %0,{v,v}; }" : "=h"(a6) : "r"(x));
  out.cols[6] = uint8_t(a6);
  uint16_t a7;
  asm volatile("{ .reg .b8 v; cvt.rn.satfinite.relu.e2m1x2.bf16x2 v,%1; mov.b16 %0,{v,v}; }" : "=h"(a7) : "r"(x));
  out.cols[7] = uint8_t(a7);
  uint16_t a8;
  asm volatile("cvt.rn.satfinite.e2m3x2.bf16x2 %0,%1;" : "=h"(a8) : "r"(x));
  out.cols[8] = a8;
  uint16_t a9;
  asm volatile("cvt.rn.satfinite.relu.e2m3x2.bf16x2 %0,%1;" : "=h"(a9) : "r"(x));
  out.cols[9] = a9;
  uint16_t a10;
  asm volatile("cvt.rn.satfinite.e3m2x2.bf16x2 %0,%1;" : "=h"(a10) : "r"(x));
  out.cols[10] = a10;
#ifdef MUTANT
  uint16_t a11;
  asm volatile("cvt.rn.satfinite.e3m2x2.bf16x2 %0,%1;" : "=h"(a11) : "r"(x));
  out.cols[11] = a11;
#else
  uint16_t a11;
  asm volatile("cvt.rn.satfinite.relu.e3m2x2.bf16x2 %0,%1;" : "=h"(a11) : "r"(x));
  out.cols[11] = a11;
#endif
  return out;
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = pack(i);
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
  for (unsigned i = 0; i < rows; ++i) out[i] = pack(i);
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
