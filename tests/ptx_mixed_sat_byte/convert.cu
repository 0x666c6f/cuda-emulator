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

struct Row { uint64_t cols[11]; };
static_assert(sizeof(Row) == 88);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  const uint32_t word = uint32_t(uint16_t(i * 40503u + 17u)) << 16 | uint16_t(i);
  const uint16_t half = uint16_t(i);
  const uint64_t edge[] = {0, 1, 126, 127, 128, 254, 255, 256, UINT64_MAX,
                           UINT64_MAX - 127, UINT64_MAX - 128, uint64_t(1) << 63};
  const uint64_t wide = i < 12 ? edge[i] : i < 32768 ? uint64_t(int(i) - 16384)
                                                    : (uint64_t(i * 0x9e3779b9u) << 32) | word;
  uint32_t v0;
#ifdef MUTANT
  asm volatile("cvt.sat.u8.s8 %0,%1;" : "=r"(v0) : "r"(word));
#else
  asm volatile("cvt.sat.s8.u8 %0,%1;" : "=r"(v0) : "r"(word));
#endif
  out.cols[0] = v0;
  uint32_t v1;
  asm volatile("cvt.sat.u8.s8 %0,%1;" : "=r"(v1) : "r"(word));
  out.cols[1] = v1;
  uint32_t v2;
  asm volatile("cvt.sat.s8.s16 %0,%1;" : "=r"(v2) : "h"(half));
  out.cols[2] = v2;
  uint32_t v3;
  asm volatile("cvt.sat.u8.s16 %0,%1;" : "=r"(v3) : "h"(half));
  out.cols[3] = v3;
  uint32_t v4;
  asm volatile("cvt.sat.s8.u16 %0,%1;" : "=r"(v4) : "h"(half));
  out.cols[4] = v4;
  uint32_t v5;
  asm volatile("cvt.sat.u8.u16 %0,%1;" : "=r"(v5) : "h"(half));
  out.cols[5] = v5;
  uint32_t v6;
  asm volatile("cvt.sat.s8.s64 %0,%1;" : "=r"(v6) : "l"(wide));
  out.cols[6] = v6;
  uint32_t v7;
#ifdef MUTANT
  asm volatile("cvt.sat.u8.u64 %0,%1;" : "=r"(v7) : "l"(wide));
#else
  asm volatile("cvt.sat.u8.s64 %0,%1;" : "=r"(v7) : "l"(wide));
#endif
  out.cols[7] = v7;
  uint32_t v8;
  asm volatile("cvt.sat.s8.u64 %0,%1;" : "=r"(v8) : "l"(wide));
  out.cols[8] = v8;
  uint32_t v9;
  asm volatile("cvt.sat.u8.u64 %0,%1;" : "=r"(v9) : "l"(wide));
  out.cols[9] = v9;
  uint16_t v10;
  asm volatile("cvt.sat.u16.s8 %0,%1;" : "=h"(v10) : "r"(word));
  out.cols[10] = v10;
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
