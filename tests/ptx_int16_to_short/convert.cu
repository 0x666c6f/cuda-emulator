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

struct Row { uint16_t cols[24]; };
static_assert(sizeof(Row) == 48);
constexpr unsigned rows = 65536;

__device__ Row convert(uint16_t input) {
  Row out{};
  asm volatile("cvt.rn.f16.s16 %0,%1;" : "=h"(out.cols[0]) : "h"(input));
  asm volatile("cvt.rz.f16.s16 %0,%1;" : "=h"(out.cols[1]) : "h"(input));
  asm volatile("cvt.rm.f16.s16 %0,%1;" : "=h"(out.cols[2]) : "h"(input));
  asm volatile("cvt.rp.f16.s16 %0,%1;" : "=h"(out.cols[3]) : "h"(input));
#ifdef MUTANT
  asm volatile("cvt.rn.f16.s16 %0,%1;" : "=h"(out.cols[4]) : "h"(input));
#else
  asm volatile("cvt.rn.sat.f16.s16 %0,%1;" : "=h"(out.cols[4]) : "h"(input));
#endif
  asm volatile("cvt.rz.sat.f16.s16 %0,%1;" : "=h"(out.cols[5]) : "h"(input));
  asm volatile("cvt.rm.sat.f16.s16 %0,%1;" : "=h"(out.cols[6]) : "h"(input));
  asm volatile("cvt.rp.sat.f16.s16 %0,%1;" : "=h"(out.cols[7]) : "h"(input));
  asm volatile("cvt.rn.f16.u16 %0,%1;" : "=h"(out.cols[8]) : "h"(input));
  asm volatile("cvt.rz.f16.u16 %0,%1;" : "=h"(out.cols[9]) : "h"(input));
  asm volatile("cvt.rm.f16.u16 %0,%1;" : "=h"(out.cols[10]) : "h"(input));
  asm volatile("cvt.rp.f16.u16 %0,%1;" : "=h"(out.cols[11]) : "h"(input));
  asm volatile("cvt.rn.sat.f16.u16 %0,%1;" : "=h"(out.cols[12]) : "h"(input));
  asm volatile("cvt.rz.sat.f16.u16 %0,%1;" : "=h"(out.cols[13]) : "h"(input));
  asm volatile("cvt.rm.sat.f16.u16 %0,%1;" : "=h"(out.cols[14]) : "h"(input));
  asm volatile("cvt.rp.sat.f16.u16 %0,%1;" : "=h"(out.cols[15]) : "h"(input));
  asm volatile("cvt.rn.bf16.s16 %0,%1;" : "=h"(out.cols[16]) : "h"(input));
  asm volatile("cvt.rz.bf16.s16 %0,%1;" : "=h"(out.cols[17]) : "h"(input));
  asm volatile("cvt.rm.bf16.s16 %0,%1;" : "=h"(out.cols[18]) : "h"(input));
  asm volatile("cvt.rp.bf16.s16 %0,%1;" : "=h"(out.cols[19]) : "h"(input));
  asm volatile("cvt.rn.bf16.u16 %0,%1;" : "=h"(out.cols[20]) : "h"(input));
  asm volatile("cvt.rz.bf16.u16 %0,%1;" : "=h"(out.cols[21]) : "h"(input));
  asm volatile("cvt.rm.bf16.u16 %0,%1;" : "=h"(out.cols[22]) : "h"(input));
#ifdef MUTANT
  asm volatile("cvt.rz.bf16.u16 %0,%1;" : "=h"(out.cols[23]) : "h"(input));
#else
  asm volatile("cvt.rp.bf16.u16 %0,%1;" : "=h"(out.cols[23]) : "h"(input));
#endif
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
