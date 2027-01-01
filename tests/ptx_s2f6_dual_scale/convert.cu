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

__device__ float sample(unsigned i) {
  uint32_t bits;
  if (i < 4096) {
    // All half-integer cells in the signed-byte range, with both neighbors.
    const int cell = int(i & 255u) - 128;
    const float midpoint = (float(cell) + 0.5f) * 0x1p-6f;
    memcpy(&bits, &midpoint, sizeof(bits));
    const unsigned phase = (i >> 8) % 4;
    if (phase == 1) --bits;
    if (phase == 2) ++bits;
    if (phase == 3) {
      const float exact = float(cell) * 0x1p-6f;
      memcpy(&bits, &exact, sizeof(bits));
    }
  } else if (i < 4104) {
    constexpr uint32_t edges[] = {0, 0x80000000u, 1, 0x80000001u,
                                  0x7f800000u, 0xff800000u, 0x7f800001u, 0xffc00001u};
    bits = edges[i - 4096];
  } else {
    bits = i * 0x9e3779b9u;
    bits ^= bits >> 16;
    bits *= 0x85ebca6bu;
    bits ^= bits >> 13;
  }
  float result;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

__device__ Row expand(unsigned i) {
  const unsigned j = (i * 40503u + 197u) & 65535u;
  const uint32_t bf = (j << 16) | i;
  const float a = sample(j), b = sample(i);
  // Visit all scale pairs. The permutation keeps scale pairing separate from payload pairing.
  const unsigned selector = (i * 48109u + 2347u) & 65535u;
  const uint16_t scales = uint16_t(selector);
  uint16_t f32, f32_relu, bf16, bf16_relu;
#ifdef MUTANT
  const uint16_t reversed = uint16_t((scales << 8) | (scales >> 8));
  asm volatile("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.f32 %0,%1,%2,%3;" : "=h"(f32) : "f"(a), "f"(b), "h"(reversed));
#else
  asm volatile("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.f32 %0,%1,%2,%3;" : "=h"(f32) : "f"(a), "f"(b), "h"(scales));
#endif
  asm volatile("cvt.rn.satfinite.relu.scaled::n2::ue8m0.s2f6x2.f32 %0,%1,%2,%3;" : "=h"(f32_relu) : "f"(a), "f"(b), "h"(scales));
  asm volatile("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.bf16x2 %0,%1,%2;" : "=h"(bf16) : "r"(bf), "h"(scales));
#ifdef MUTANT
  asm volatile("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.bf16x2 %0,%1,%2;" : "=h"(bf16_relu) : "r"(bf), "h"(scales));
#else
  asm volatile("cvt.rn.satfinite.relu.scaled::n2::ue8m0.s2f6x2.bf16x2 %0,%1,%2;" : "=h"(bf16_relu) : "r"(bf), "h"(scales));
#endif
  return {f32, f32_relu, bf16, bf16_relu};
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
