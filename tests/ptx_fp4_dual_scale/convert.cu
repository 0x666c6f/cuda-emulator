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
  Row out{};
  const uint16_t packed = uint16_t(i % 256u);
  const unsigned lo = i / 256u;
  const unsigned hi = (73u * lo + 17u * packed + 27u) % 256u;
  const uint16_t scales = uint16_t((hi << 8) | lo);
#ifdef MUTANT
  const uint16_t swapped = uint16_t(scales << 8 | scales >> 8);
#endif
#ifdef MUTANT
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,a,%2; }" : "=r"(out.cols[0]) : "h"(packed), "h"(swapped));
#else
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,a,%2; }" : "=r"(out.cols[0]) : "h"(packed), "h"(scales));
#endif
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; cvt.rn.relu.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,a,%2; }" : "=r"(out.cols[1]) : "h"(packed), "h"(scales));
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,a,%2; }" : "=r"(out.cols[2]) : "h"(packed), "h"(scales));
#ifdef MUTANT
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,a,%2; }" : "=r"(out.cols[3]) : "h"(packed), "h"(scales));
#else
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; cvt.rn.relu.satfinite.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,a,%2; }" : "=r"(out.cols[3]) : "h"(packed), "h"(scales));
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
