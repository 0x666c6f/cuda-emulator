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

struct Row { uint32_t cols[6]; };
static_assert(sizeof(Row) == 24);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  const uint16_t input = uint16_t(i);
  float converted;
  asm volatile("cvt.f32.f16 %0,%1;" : "=f"(converted) : "h"(input));
  memcpy(&out.cols[0], &converted, sizeof(converted));
#ifdef MUTANT
  asm volatile("cvt.f32.f16 %0,%1;" : "=f"(converted) : "h"(input));
#else
  asm volatile("cvt.sat.f32.f16 %0,%1;" : "=f"(converted) : "h"(input));
#endif
  memcpy(&out.cols[1], &converted, sizeof(converted));
  asm volatile("cvt.ftz.f32.f16 %0,%1;" : "=f"(converted) : "h"(input));
  memcpy(&out.cols[2], &converted, sizeof(converted));
  asm volatile("cvt.ftz.sat.f32.f16 %0,%1;" : "=f"(converted) : "h"(input));
  memcpy(&out.cols[3], &converted, sizeof(converted));
  asm volatile("cvt.f32.bf16 %0,%1;" : "=f"(converted) : "h"(input));
  memcpy(&out.cols[4], &converted, sizeof(converted));
#ifdef MUTANT
  asm volatile("cvt.f32.bf16 %0,%1;" : "=f"(converted) : "h"(input));
#else
  asm volatile("cvt.ftz.f32.bf16 %0,%1;" : "=f"(converted) : "h"(input));
#endif
  memcpy(&out.cols[5], &converted, sizeof(converted));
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
