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

struct Row {
  uint32_t e4, e4_relu, e5, e5_relu;
};
static_assert(sizeof(Row) == 16);
constexpr unsigned rows = 65536;

__device__ Row expand(uint16_t input) {
  Row out;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(out.e4) : "h"(input));
#ifdef MUTANT
  const auto swapped = static_cast<uint16_t>((input >> 8) | (input << 8));
  asm volatile("cvt.rn.relu.f16x2.e4m3x2 %0,%1;" : "=r"(out.e4_relu) : "h"(swapped));
#else
  asm volatile("cvt.rn.relu.f16x2.e4m3x2 %0,%1;" : "=r"(out.e4_relu) : "h"(input));
#endif
  asm volatile("cvt.rn.f16x2.e5m2x2 %0,%1;" : "=r"(out.e5) : "h"(input));
  asm volatile("cvt.rn.relu.f16x2.e5m2x2 %0,%1;" : "=r"(out.e5_relu) : "h"(input));
  return out;
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = expand(static_cast<uint16_t>(i));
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
  for (unsigned i = 0; i < rows; ++i) out[i] = expand(static_cast<uint16_t>(i));
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
