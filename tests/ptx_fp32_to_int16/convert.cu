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

struct Row { uint16_t cols[16]; };
static_assert(sizeof(Row) == 32);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  uint32_t word;
  const uint32_t sign = (i & 1u) << 31;
  if (i < 0x4000u) {
    // Symmetric subnormal samples, with signed zero and the normals beside them.
    word = sign | ((i >> 1) * 1025u);
  } else if (i < 0x8000u) {
    const uint32_t boundary[] = {0, 0x007fffffu, 0x00800000u, 0x3f000000u,
                                 0x46ffff00u, 0x47000000u, 0x477fff00u, 0x47800000u};
    const int delta = int((i >> 4) & 1023u) - 512;
    const uint32_t center = boundary[(i >> 1) & 7u];
    word = sign | (center ? center + uint32_t(delta) : uint32_t(delta + 512));
  } else if (i < 0xc000u) {
    word = sign | (0x7f800000u + (i % 0x4000u >> 1) * 1024u);
  } else {
    const uint32_t mixed = i * 0x9e3779b9u;
    word = mixed ^ (mixed >> 15);
  }
  float input;
  memcpy(&input, &word, sizeof(input));
#ifdef MUTANT
  asm volatile("cvt.rzi.s16.f32 %0,%1;" : "=h"(out.cols[0]) : "f"(input));
#else
  asm volatile("cvt.rni.s16.f32 %0,%1;" : "=h"(out.cols[0]) : "f"(input));
#endif
  asm volatile("cvt.rzi.s16.f32 %0,%1;" : "=h"(out.cols[1]) : "f"(input));
  asm volatile("cvt.rmi.s16.f32 %0,%1;" : "=h"(out.cols[2]) : "f"(input));
  asm volatile("cvt.rpi.s16.f32 %0,%1;" : "=h"(out.cols[3]) : "f"(input));
  asm volatile("cvt.rni.ftz.s16.f32 %0,%1;" : "=h"(out.cols[4]) : "f"(input));
  asm volatile("cvt.rzi.ftz.s16.f32 %0,%1;" : "=h"(out.cols[5]) : "f"(input));
  asm volatile("cvt.rmi.ftz.s16.f32 %0,%1;" : "=h"(out.cols[6]) : "f"(input));
  asm volatile("cvt.rpi.ftz.s16.f32 %0,%1;" : "=h"(out.cols[7]) : "f"(input));
  asm volatile("cvt.rni.u16.f32 %0,%1;" : "=h"(out.cols[8]) : "f"(input));
  asm volatile("cvt.rzi.u16.f32 %0,%1;" : "=h"(out.cols[9]) : "f"(input));
  asm volatile("cvt.rmi.u16.f32 %0,%1;" : "=h"(out.cols[10]) : "f"(input));
  asm volatile("cvt.rpi.u16.f32 %0,%1;" : "=h"(out.cols[11]) : "f"(input));
  asm volatile("cvt.rni.ftz.u16.f32 %0,%1;" : "=h"(out.cols[12]) : "f"(input));
  asm volatile("cvt.rzi.ftz.u16.f32 %0,%1;" : "=h"(out.cols[13]) : "f"(input));
  asm volatile("cvt.rmi.ftz.u16.f32 %0,%1;" : "=h"(out.cols[14]) : "f"(input));
#ifdef MUTANT
  asm volatile("cvt.rpi.u16.f32 %0,%1;" : "=h"(out.cols[15]) : "f"(input));
#else
  asm volatile("cvt.rpi.ftz.u16.f32 %0,%1;" : "=h"(out.cols[15]) : "f"(input));
#endif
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
