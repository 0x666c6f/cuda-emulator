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

struct Row { uint64_t cols[2]; };
static_assert(sizeof(Row) == 16);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  const uint32_t a = i & 1 ? 0xffffffffu : i * 0x9e3779b9u;
  const uint32_t b = i & 2 ? 0 : i * 0x85ebca6bu;
  uint32_t low, flag;
#ifdef MUTANT
  const uint32_t changed = 0;
#else
  const uint32_t changed = b;
#endif
  asm volatile("add.cc.u32 %0,%2,%3; addc.u32 %1,0,0;"
               : "=r"(low), "=r"(flag) : "r"(a), "r"(changed));
  out.cols[0] = (uint64_t(flag) << 32) | low;
  asm volatile("sub.cc.u32 %0,%2,%3; subc.u32 %1,0,0;"
               : "=r"(low), "=r"(flag) : "r"(a), "r"(changed));
  out.cols[1] = (uint64_t(flag) << 32) | low;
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
