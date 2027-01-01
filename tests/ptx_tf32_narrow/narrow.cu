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

constexpr unsigned rows = 262144, forms = 10;
struct Row { uint32_t bits[forms]; };
static_assert(sizeof(Row) == forms * sizeof(uint32_t));

__device__ uint32_t sample(unsigned i) {
  constexpr uint32_t base[] = {
    0x00000000, 0x007fe000, 0x00800000, 0x3f7fe000,
    0x3f800000, 0x3f802000, 0x7f7fe000, 0x7f800000,
    0x80000000, 0x807fe000, 0x80800000, 0xbf800000,
    0xbf802000, 0xff7fe000, 0xff800000, 0xffc00000,
  };
  if (i < rows / 2) return base[i >> 13] | (i & 8191u);
  uint32_t x = i;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

__device__ Row narrow(unsigned i) {
  const uint32_t input = sample(i);
  float value;
  memcpy(&value, &input, sizeof(value));
  Row out;
#ifdef MUTANT
  asm volatile("cvt.rn.tf32.f32 %0,%1;" : "=r"(out.bits[0]) : "f"(value));
#else
  asm volatile("cvt.rna.tf32.f32 %0,%1;" : "=r"(out.bits[0]) : "f"(value));
#endif
  asm volatile("cvt.rna.satfinite.tf32.f32 %0,%1;" : "=r"(out.bits[1]) : "f"(value));
  asm volatile("cvt.rn.tf32.f32 %0,%1;" : "=r"(out.bits[2]) : "f"(value));
  asm volatile("cvt.rn.satfinite.tf32.f32 %0,%1;" : "=r"(out.bits[3]) : "f"(value));
  asm volatile("cvt.rn.relu.tf32.f32 %0,%1;" : "=r"(out.bits[4]) : "f"(value));
  asm volatile("cvt.rn.satfinite.relu.tf32.f32 %0,%1;" : "=r"(out.bits[5]) : "f"(value));
  asm volatile("cvt.rz.tf32.f32 %0,%1;" : "=r"(out.bits[6]) : "f"(value));
  asm volatile("cvt.rz.satfinite.tf32.f32 %0,%1;" : "=r"(out.bits[7]) : "f"(value));
  asm volatile("cvt.rz.relu.tf32.f32 %0,%1;" : "=r"(out.bits[8]) : "f"(value));
  asm volatile("cvt.rz.satfinite.relu.tf32.f32 %0,%1;" : "=r"(out.bits[9]) : "f"(value));
  return out;
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = narrow(i);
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
  for (unsigned i = 0; i < rows; ++i) out[i] = narrow(i);
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
