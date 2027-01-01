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
constexpr unsigned rows = 262144;

// Lift raw half encodings into binary32 without arithmetic. Preserve NaN
// payloads so signaling and quiet encodings both reach the native instruction.
__device__ uint32_t lift(unsigned word) {
  const uint32_t sign = (word & 0x8000u) << 16;
  const unsigned exp = (word >> 10) & 31u;
  unsigned mantissa = word & 1023u;
  if (exp == 31) return sign | 0x7f800000u | (mantissa << 13);
  if (exp) return sign | ((exp + 112) << 23) | (mantissa << 13);
  if (!mantissa) return sign;
  unsigned shifted_exp = 113;
  while (mantissa < 1024) {
    mantissa <<= 1;
    --shifted_exp;
  }
  return sign | (shifted_exp << 23) | ((mantissa & 1023u) << 13);
}

__device__ float sample(unsigned index, bool bfloat) {
  uint32_t word;
  if (index < 196608) {
    word = bfloat ? (index & 65535u) << 16 : lift(index & 65535u);
    const auto magnitude = word & 0x7fffffffu;
    if (magnitude && magnitude < 0x7f800000u) {
      if (index >> 16 == 1) --word;
      if (index >> 16 == 2) ++word;
    }
  } else {
    word = index ^ 0x413744a7u;
    word ^= word >> 16;
    word *= 0x7feb352du;
    word ^= word >> 15;
    word *= 0x846ca68bu;
    word ^= word >> 16;
  }
  float out;
  memcpy(&out, &word, sizeof(out));
  return out;
}

__device__ Row narrow(unsigned i) {
  Row out{};
  const unsigned j = (i * 40503u + 197u) & (rows - 1);
  const float a0 = sample(j, false), b0 = sample(i, false);
  asm volatile("cvt.rz.f16x2.f32 %0,%1,%2;" : "=r"(out.cols[0]) : "f"(a0), "f"(b0));
  asm volatile("cvt.rz.relu.f16x2.f32 %0,%1,%2;" : "=r"(out.cols[1]) : "f"(a0), "f"(b0));
#ifdef MUTANT
  asm volatile("cvt.rz.f16x2.f32 %0,%1,%2;" : "=r"(out.cols[2]) : "f"(a0), "f"(b0));
#else
  asm volatile("cvt.rz.satfinite.f16x2.f32 %0,%1,%2;" : "=r"(out.cols[2]) : "f"(a0), "f"(b0));
#endif
  asm volatile("cvt.rz.relu.satfinite.f16x2.f32 %0,%1,%2;" : "=r"(out.cols[3]) : "f"(a0), "f"(b0));
  const float a4 = sample(j, true), b4 = sample(i, true);
  asm volatile("cvt.rz.bf16x2.f32 %0,%1,%2;" : "=r"(out.cols[4]) : "f"(a4), "f"(b4));
  asm volatile("cvt.rz.relu.bf16x2.f32 %0,%1,%2;" : "=r"(out.cols[5]) : "f"(a4), "f"(b4));
  asm volatile("cvt.rz.satfinite.bf16x2.f32 %0,%1,%2;" : "=r"(out.cols[6]) : "f"(a4), "f"(b4));
#ifdef MUTANT
  asm volatile("cvt.rz.satfinite.bf16x2.f32 %0,%1,%2;" : "=r"(out.cols[7]) : "f"(a4), "f"(b4));
#else
  asm volatile("cvt.rz.relu.satfinite.bf16x2.f32 %0,%1,%2;" : "=r"(out.cols[7]) : "f"(a4), "f"(b4));
#endif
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
