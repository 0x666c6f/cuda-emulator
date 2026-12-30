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

struct Row { uint32_t cols[9]; };
static_assert(sizeof(Row) == 36);
constexpr unsigned rows = 65536;

__device__ float scale_input(unsigned i) {
  constexpr uint32_t fractions[] = {0, 1, 0x3fffff, 0x400000, 0x400001, 0x7fffff};
  const unsigned pattern = (i >> 9) % 8;
  const uint32_t frac = pattern < 6 ? fractions[pattern] : ((i * 0x9e3779b9u) & 0x7fffffu);
  const uint32_t bits = ((i & 256u) << 23) | ((i & 255u) << 23) | frac;
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ Row expand(unsigned i) {
  Row out{};
  const uint32_t hi = (i * 40503u + 197u) & 65535u;
  const uint32_t pair = (hi << 16) | i;
  const float a = scale_input(hi), b = scale_input(i);
  uint16_t v0;
  asm volatile("cvt.rz.ue8m0x2.f32 %0,%1,%2;" : "=h"(v0) : "f"(a), "f"(b));
  out.cols[0] = v0;
  uint16_t v1;
#ifdef MUTANT
  asm volatile("cvt.rz.ue8m0x2.f32 %0,%1,%2;" : "=h"(v1) : "f"(a), "f"(b));
#else
  asm volatile("cvt.rp.ue8m0x2.f32 %0,%1,%2;" : "=h"(v1) : "f"(a), "f"(b));
#endif
  out.cols[1] = v1;
  uint16_t v2;
  asm volatile("cvt.rz.satfinite.ue8m0x2.f32 %0,%1,%2;" : "=h"(v2) : "f"(a), "f"(b));
  out.cols[2] = v2;
  uint16_t v3;
  asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0,%1,%2;" : "=h"(v3) : "f"(a), "f"(b));
  out.cols[3] = v3;
  uint16_t v4;
  asm volatile("cvt.rz.ue8m0x2.bf16x2 %0,%1;" : "=h"(v4) : "r"(pair));
  out.cols[4] = v4;
  uint16_t v5;
  asm volatile("cvt.rp.ue8m0x2.bf16x2 %0,%1;" : "=h"(v5) : "r"(pair));
  out.cols[5] = v5;
  uint16_t v6;
  asm volatile("cvt.rz.satfinite.ue8m0x2.bf16x2 %0,%1;" : "=h"(v6) : "r"(pair));
  out.cols[6] = v6;
  uint16_t v7;
  asm volatile("cvt.rp.satfinite.ue8m0x2.bf16x2 %0,%1;" : "=h"(v7) : "r"(pair));
  out.cols[7] = v7;
  const uint16_t bytes = uint16_t(i);
#ifdef MUTANT
  const uint16_t reversed = uint16_t((bytes << 8) | (bytes >> 8));
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0,%1;" : "=r"(out.cols[8]) : "h"(reversed));
#else
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0,%1;" : "=r"(out.cols[8]) : "h"(bytes));
#endif
  return out;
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
