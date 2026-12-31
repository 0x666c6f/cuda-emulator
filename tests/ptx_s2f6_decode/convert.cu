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

struct Row { uint32_t cols[4]; };
static_assert(sizeof(Row) == 16);
constexpr unsigned rows = 65536;

__device__ Row expand(unsigned i) {
  Row result{};
  const auto x = uint16_t(i);
#ifdef MUTANT
  const auto swapped = uint16_t((x << 8) | (x >> 8));
  asm volatile("cvt.rn.bf16x2.s2f6x2 %0,%1;" : "=r"(result.cols[0]) : "h"(swapped));
#else
  asm volatile("cvt.rn.bf16x2.s2f6x2 %0,%1;" : "=r"(result.cols[0]) : "h"(x));
#endif
  asm volatile("cvt.rn.relu.bf16x2.s2f6x2 %0,%1;" : "=r"(result.cols[1]) : "h"(x));
  asm volatile("cvt.rn.satfinite.bf16x2.s2f6x2 %0,%1;" : "=r"(result.cols[2]) : "h"(x));
#ifdef MUTANT
  asm volatile("cvt.rn.satfinite.bf16x2.s2f6x2 %0,%1;" : "=r"(result.cols[3]) : "h"(x));
#else
  asm volatile("cvt.rn.relu.satfinite.bf16x2.s2f6x2 %0,%1;" : "=r"(result.cols[3]) : "h"(x));
#endif
  return result;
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
