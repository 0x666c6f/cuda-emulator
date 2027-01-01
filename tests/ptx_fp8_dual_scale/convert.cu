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

struct Row { uint32_t cols[8]; };
static_assert(sizeof(Row) == 32);
constexpr unsigned rows = 65536;

__device__ Row expand(unsigned i) {
  Row out{};
  const unsigned peer = (i * 40503u + 197u) & 65535u;
  const uint16_t packed = uint16_t((peer & 255u) << 8 | (i & 255u));
  const uint16_t scales = uint16_t((peer & 65280u) | (i >> 8));
#ifdef MUTANT
  const uint16_t swapped = uint16_t(scales << 8 | scales >> 8);
#endif
#ifdef MUTANT
  asm volatile("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(out.cols[0]) : "h"(packed), "h"(swapped));
#else
  asm volatile("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(out.cols[0]) : "h"(packed), "h"(scales));
#endif
  asm volatile("cvt.rn.relu.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(out.cols[1]) : "h"(packed), "h"(scales));
  asm volatile("cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(out.cols[2]) : "h"(packed), "h"(scales));
  asm volatile("cvt.rn.relu.satfinite.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;" : "=r"(out.cols[3]) : "h"(packed), "h"(scales));
  asm volatile("cvt.rn.scaled::n2::ue8m0.bf16x2.e5m2x2 %0,%1,%2;" : "=r"(out.cols[4]) : "h"(packed), "h"(scales));
  asm volatile("cvt.rn.relu.scaled::n2::ue8m0.bf16x2.e5m2x2 %0,%1,%2;" : "=r"(out.cols[5]) : "h"(packed), "h"(scales));
#ifdef MUTANT
  asm volatile("cvt.rn.scaled::n2::ue8m0.bf16x2.e5m2x2 %0,%1,%2;" : "=r"(out.cols[6]) : "h"(packed), "h"(scales));
#else
  asm volatile("cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e5m2x2 %0,%1,%2;" : "=r"(out.cols[6]) : "h"(packed), "h"(scales));
#endif
  asm volatile("cvt.rn.relu.satfinite.scaled::n2::ue8m0.bf16x2.e5m2x2 %0,%1,%2;" : "=r"(out.cols[7]) : "h"(packed), "h"(scales));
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
