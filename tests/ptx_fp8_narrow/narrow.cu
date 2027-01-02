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

// The multiplier is odd. Over the sweep both lanes visit every binary16 word.
__device__ Row narrow(uint16_t code) {
  const uint32_t other = (uint32_t(code) * 40503u + 197u) & 0xffffu;
  const uint32_t input = (other << 16) | code;
  uint16_t e4, e4_relu, e5, e5_relu;
  asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;" : "=h"(e4) : "r"(input));
#ifdef MUTANT
  asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;" : "=h"(e4_relu) : "r"(input));
#else
  asm volatile("cvt.rn.satfinite.relu.e4m3x2.f16x2 %0,%1;" : "=h"(e4_relu) : "r"(input));
#endif
  asm volatile("cvt.rn.satfinite.e5m2x2.f16x2 %0,%1;" : "=h"(e5) : "r"(input));
  asm volatile("cvt.rn.satfinite.relu.e5m2x2.f16x2 %0,%1;" : "=h"(e5_relu) : "r"(input));
  return {e4, e4_relu, e5, e5_relu};
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = narrow(static_cast<uint16_t>(i));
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
  for (unsigned i = 0; i < rows; ++i) out[i] = narrow(static_cast<uint16_t>(i));
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
