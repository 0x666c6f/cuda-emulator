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

struct Row { uint16_t cols[16]; };
static_assert(sizeof(Row) == 32);
constexpr unsigned rows = 65536;

__device__ Row convert(uint16_t input) {
  Row out{};
#ifdef MUTANT
  asm volatile("cvt.rzi.s16.f16 %0,%1;" : "=h"(out.cols[0]) : "h"(input));
#else
  asm volatile("cvt.rni.s16.f16 %0,%1;" : "=h"(out.cols[0]) : "h"(input));
#endif
  asm volatile("cvt.rzi.s16.f16 %0,%1;" : "=h"(out.cols[1]) : "h"(input));
  asm volatile("cvt.rmi.s16.f16 %0,%1;" : "=h"(out.cols[2]) : "h"(input));
  asm volatile("cvt.rpi.s16.f16 %0,%1;" : "=h"(out.cols[3]) : "h"(input));
  asm volatile("cvt.rni.u16.f16 %0,%1;" : "=h"(out.cols[4]) : "h"(input));
  asm volatile("cvt.rzi.u16.f16 %0,%1;" : "=h"(out.cols[5]) : "h"(input));
  asm volatile("cvt.rmi.u16.f16 %0,%1;" : "=h"(out.cols[6]) : "h"(input));
  asm volatile("cvt.rpi.u16.f16 %0,%1;" : "=h"(out.cols[7]) : "h"(input));
  asm volatile("cvt.rni.s16.bf16 %0,%1;" : "=h"(out.cols[8]) : "h"(input));
  asm volatile("cvt.rzi.s16.bf16 %0,%1;" : "=h"(out.cols[9]) : "h"(input));
  asm volatile("cvt.rmi.s16.bf16 %0,%1;" : "=h"(out.cols[10]) : "h"(input));
  asm volatile("cvt.rpi.s16.bf16 %0,%1;" : "=h"(out.cols[11]) : "h"(input));
  asm volatile("cvt.rni.u16.bf16 %0,%1;" : "=h"(out.cols[12]) : "h"(input));
  asm volatile("cvt.rzi.u16.bf16 %0,%1;" : "=h"(out.cols[13]) : "h"(input));
#ifdef MUTANT
  asm volatile("cvt.rpi.u16.bf16 %0,%1;" : "=h"(out.cols[14]) : "h"(input));
#else
  asm volatile("cvt.rmi.u16.bf16 %0,%1;" : "=h"(out.cols[14]) : "h"(input));
#endif
  asm volatile("cvt.rpi.u16.bf16 %0,%1;" : "=h"(out.cols[15]) : "h"(input));
  return out;
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = convert(uint16_t(i));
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
  for (unsigned i = 0; i < rows; ++i) out[i] = convert(uint16_t(i));
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
