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

struct Row { uint64_t cols[16]; };
static_assert(sizeof(Row) == 128);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  const uint16_t input = uint16_t(i);
  float single;
  double wide;
  uint32_t bits;
  asm volatile("cvt.rn.f32.s8 %0,%1;" : "=f"(single) : "h"(input));
  memcpy(&bits, &single, sizeof(bits));
  out.cols[0] = bits;
#ifdef MUTANT
  asm volatile("cvt.rn.f32.s8 %0,%1;" : "=f"(single) : "h"(input));
#else
  asm volatile("cvt.rn.sat.f32.s8 %0,%1;" : "=f"(single) : "h"(input));
#endif
  memcpy(&bits, &single, sizeof(bits));
  out.cols[1] = bits;
  asm volatile("cvt.rn.f32.u8 %0,%1;" : "=f"(single) : "h"(input));
  memcpy(&bits, &single, sizeof(bits));
  out.cols[2] = bits;
  asm volatile("cvt.rn.sat.f32.u8 %0,%1;" : "=f"(single) : "h"(input));
  memcpy(&bits, &single, sizeof(bits));
  out.cols[3] = bits;
  asm volatile("cvt.rn.f32.s16 %0,%1;" : "=f"(single) : "h"(input));
  memcpy(&bits, &single, sizeof(bits));
  out.cols[4] = bits;
  asm volatile("cvt.rn.sat.f32.s16 %0,%1;" : "=f"(single) : "h"(input));
  memcpy(&bits, &single, sizeof(bits));
  out.cols[5] = bits;
  asm volatile("cvt.rn.f32.u16 %0,%1;" : "=f"(single) : "h"(input));
  memcpy(&bits, &single, sizeof(bits));
  out.cols[6] = bits;
  asm volatile("cvt.rn.sat.f32.u16 %0,%1;" : "=f"(single) : "h"(input));
  memcpy(&bits, &single, sizeof(bits));
  out.cols[7] = bits;
  asm volatile("cvt.rn.f64.s8 %0,%1;" : "=d"(wide) : "h"(input));
  memcpy(&out.cols[8], &wide, sizeof(wide));
  asm volatile("cvt.rn.sat.f64.s8 %0,%1;" : "=d"(wide) : "h"(input));
  memcpy(&out.cols[9], &wide, sizeof(wide));
  asm volatile("cvt.rn.f64.u8 %0,%1;" : "=d"(wide) : "h"(input));
  memcpy(&out.cols[10], &wide, sizeof(wide));
  asm volatile("cvt.rn.sat.f64.u8 %0,%1;" : "=d"(wide) : "h"(input));
  memcpy(&out.cols[11], &wide, sizeof(wide));
  asm volatile("cvt.rn.f64.s16 %0,%1;" : "=d"(wide) : "h"(input));
  memcpy(&out.cols[12], &wide, sizeof(wide));
  asm volatile("cvt.rn.sat.f64.s16 %0,%1;" : "=d"(wide) : "h"(input));
  memcpy(&out.cols[13], &wide, sizeof(wide));
#ifdef MUTANT
  asm volatile("cvt.rn.f64.s16 %0,%1;" : "=d"(wide) : "h"(input));
#else
  asm volatile("cvt.rn.f64.u16 %0,%1;" : "=d"(wide) : "h"(input));
#endif
  memcpy(&out.cols[14], &wide, sizeof(wide));
  asm volatile("cvt.rn.sat.f64.u16 %0,%1;" : "=d"(wide) : "h"(input));
  memcpy(&out.cols[15], &wide, sizeof(wide));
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
