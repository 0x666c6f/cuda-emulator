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

struct Row { uint64_t cols[3]; };
static_assert(sizeof(Row) == 24);
constexpr unsigned rows = 65536;

__device__ uint64_t word(double value) {
  uint64_t raw;
  memcpy(&raw, &value, sizeof(raw));
  return raw;
}

__device__ Row expand(unsigned i) {
  const uint16_t source = uint16_t(i);
  double half, clamped, bfloat;
  asm volatile("cvt.f64.f16 %0,%1;" : "=d"(half) : "h"(source));
#ifdef MUTANT
  asm volatile("cvt.f64.f16 %0,%1;" : "=d"(clamped) : "h"(source));
#else
  asm volatile("cvt.sat.f64.f16 %0,%1;" : "=d"(clamped) : "h"(source));
#endif
  asm volatile("cvt.f64.bf16 %0,%1;" : "=d"(bfloat) : "h"(source));
  uint64_t bf_word = word(bfloat);
#ifdef MUTANT
  // Remove quiet-NaN payload bits without perturbing finite inputs or infinity.
  if ((source & 0x7fffu) > 0x7f80u) bf_word &= 0xfff8000000000000ull;
#endif
  return {word(half), word(clamped), bf_word};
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
