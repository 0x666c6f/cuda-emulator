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

__device__ Row convert(unsigned i) {
  Row out{};
  // Walk encoding midpoints and include a dispersed full-width sample.
  const uint64_t mixed = (uint64_t(i) + 1) * 0x9e3779b97f4a7c15ull;
  const unsigned exponent = (i >> 9) & 63;
  const unsigned fraction = (i >> 2) & 127;
  const unsigned shift = exponent > 7 ? exponent - 7 : 0;
  const uint64_t midpoint = (uint64_t(128 + fraction) << shift) + ((uint64_t(1) << shift) >> 1);
  const uint64_t edge = midpoint + uint64_t(int(i & 3) - 1);
  const uint64_t large = i & 0x8000 ? (mixed ^ (mixed >> 27)) : edge;
  const uint32_t small = i & 0x8000 ? uint32_t(mixed >> 32) : uint32_t(edge >> (shift > 23 ? shift - 23 : 0));
  const uint64_t input64 = i & 0x100 ? uint64_t(0) - large : large;
  const uint32_t input32 = i & 0x100 ? uint32_t(0) - small : small;
  asm volatile("cvt.rn.bf16.s32 %0,%1;" : "=h"(out.cols[0]) : "r"(input32));
  asm volatile("cvt.rz.bf16.s32 %0,%1;" : "=h"(out.cols[1]) : "r"(input32));
  asm volatile("cvt.rm.bf16.s32 %0,%1;" : "=h"(out.cols[2]) : "r"(input32));
#ifdef MUTANT
  asm volatile("cvt.rz.bf16.s32 %0,%1;" : "=h"(out.cols[3]) : "r"(input32));
#else
  asm volatile("cvt.rp.bf16.s32 %0,%1;" : "=h"(out.cols[3]) : "r"(input32));
#endif
  asm volatile("cvt.rn.bf16.u32 %0,%1;" : "=h"(out.cols[4]) : "r"(input32));
  asm volatile("cvt.rz.bf16.u32 %0,%1;" : "=h"(out.cols[5]) : "r"(input32));
  asm volatile("cvt.rm.bf16.u32 %0,%1;" : "=h"(out.cols[6]) : "r"(input32));
  asm volatile("cvt.rp.bf16.u32 %0,%1;" : "=h"(out.cols[7]) : "r"(input32));
  asm volatile("cvt.rn.bf16.s64 %0,%1;" : "=h"(out.cols[8]) : "l"(input64));
  asm volatile("cvt.rz.bf16.s64 %0,%1;" : "=h"(out.cols[9]) : "l"(input64));
  asm volatile("cvt.rm.bf16.s64 %0,%1;" : "=h"(out.cols[10]) : "l"(input64));
  asm volatile("cvt.rp.bf16.s64 %0,%1;" : "=h"(out.cols[11]) : "l"(input64));
#ifdef MUTANT
  asm volatile("cvt.rn.bf16.s64 %0,%1;" : "=h"(out.cols[12]) : "l"(input64));
#else
  asm volatile("cvt.rn.bf16.u64 %0,%1;" : "=h"(out.cols[12]) : "l"(input64));
#endif
  asm volatile("cvt.rz.bf16.u64 %0,%1;" : "=h"(out.cols[13]) : "l"(input64));
  asm volatile("cvt.rm.bf16.u64 %0,%1;" : "=h"(out.cols[14]) : "l"(input64));
  asm volatile("cvt.rp.bf16.u64 %0,%1;" : "=h"(out.cols[15]) : "l"(input64));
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
