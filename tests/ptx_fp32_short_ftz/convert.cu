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

struct Row { uint32_t cols[16]; };
static_assert(sizeof(Row) == 64);
constexpr unsigned rows = 65536;

__device__ uint32_t input(unsigned i) {
  const uint32_t sign = (i & 1u) << 31;
  const uint32_t n = i >> 4;
  switch ((i >> 1) & 7) {
    case 0: return sign | ((n * 104729u) & 0x7fffffu);
    case 1: return (sign | 0x00800000u) + n - 2048u;
    case 2: return (sign | 0x33800000u) + n - 2048u;
    case 3: return (sign | 0x387fe000u) + n - 2048u;
    case 4: return (sign | 0x477ff000u) + n - 2048u;
    case 5: return sign | 0x7f800000u | ((n * 262147u) & 0x7fffffu);
    case 6: return sign | ((n * 0x85ebca6bu) & 0x7fffffffu);
    default: return sign | (n << 16) | (0x7fffu + n % 3u);
  }
}

__device__ Row expand(unsigned i) {
  Row out{};
  const uint32_t word = input(i);
  float x;
  memcpy(&x, &word, sizeof(x));
#ifdef MUTANT
  const uint32_t flushed_word = (word & 0x7fffffffu) < 0x00800000u ? word & 0x80000000u : word;
  float flushed;
  memcpy(&flushed, &flushed_word, sizeof(flushed));
#endif
  uint16_t v0;
  asm volatile("cvt.rn.f16.f32 %0,%1;" : "=h"(v0) : "f"(x));
  out.cols[0] = v0;
  uint16_t v1;
  asm volatile("cvt.rz.f16.f32 %0,%1;" : "=h"(v1) : "f"(x));
  out.cols[1] = v1;
  uint16_t v2;
  asm volatile("cvt.rm.f16.f32 %0,%1;" : "=h"(v2) : "f"(x));
  out.cols[2] = v2;
  uint16_t v3;
  asm volatile("cvt.rp.f16.f32 %0,%1;" : "=h"(v3) : "f"(x));
  out.cols[3] = v3;
  uint16_t v4;
  asm volatile("cvt.rn.ftz.f16.f32 %0,%1;" : "=h"(v4) : "f"(x));
  out.cols[4] = v4;
  uint16_t v5;
  asm volatile("cvt.rz.ftz.f16.f32 %0,%1;" : "=h"(v5) : "f"(x));
  out.cols[5] = v5;
  uint16_t v6;
  asm volatile("cvt.rm.ftz.f16.f32 %0,%1;" : "=h"(v6) : "f"(x));
  out.cols[6] = v6;
  uint16_t v7;
#ifdef MUTANT
  asm volatile("cvt.rp.ftz.f16.f32 %0,%1;" : "=h"(v7) : "f"(flushed));
#else
  asm volatile("cvt.rp.ftz.f16.f32 %0,%1;" : "=h"(v7) : "f"(x));
#endif
  out.cols[7] = v7;
  uint16_t v8;
  asm volatile("cvt.rn.bf16.f32 %0,%1;" : "=h"(v8) : "f"(x));
  out.cols[8] = v8;
  uint16_t v9;
  asm volatile("cvt.rz.bf16.f32 %0,%1;" : "=h"(v9) : "f"(x));
  out.cols[9] = v9;
  uint16_t v10;
  asm volatile("cvt.rm.bf16.f32 %0,%1;" : "=h"(v10) : "f"(x));
  out.cols[10] = v10;
  uint16_t v11;
  asm volatile("cvt.rp.bf16.f32 %0,%1;" : "=h"(v11) : "f"(x));
  out.cols[11] = v11;
  uint16_t v12;
  asm volatile("cvt.rn.ftz.bf16.f32 %0,%1;" : "=h"(v12) : "f"(x));
  out.cols[12] = v12;
  uint16_t v13;
  asm volatile("cvt.rz.ftz.bf16.f32 %0,%1;" : "=h"(v13) : "f"(x));
  out.cols[13] = v13;
  uint16_t v14;
  asm volatile("cvt.rm.ftz.bf16.f32 %0,%1;" : "=h"(v14) : "f"(x));
  out.cols[14] = v14;
  uint16_t v15;
#ifdef MUTANT
  asm volatile("cvt.rp.bf16.f32 %0,%1;" : "=h"(v15) : "f"(x));
#else
  asm volatile("cvt.rp.ftz.bf16.f32 %0,%1;" : "=h"(v15) : "f"(x));
#endif
  out.cols[15] = v15;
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
