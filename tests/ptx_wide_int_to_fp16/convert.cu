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
  // Dense small integers and overflow neighbors, plus full-width inputs.
  const uint64_t endpoints[] = {0, 1, 65503, 65504, 65505, 65519, 65520, 65521,
                                65535, 65536, 0x7fffffffull, 0x80000000ull,
                                0xffffffffull, 0x7fffffffffffffffull,
                                0x8000000000000000ull, 0xffffffffffffffffull};
  const uint64_t mixed = (uint64_t(i) + 1) * 0x9e3779b97f4a7c15ull;
  const uint64_t sample = i < 32 ? endpoints[i % 16] :
                          i < 32768 ? (i * 2u + ((i >> 10) & 1u)) :
                          i < 49152 ? (57344u + (i % 8192u)) : mixed ^ (mixed >> 27);
  const uint64_t signed64 = (i < 32 ? i & 16u : i & 128u) ? uint64_t(0) - sample : sample;
  const uint32_t signed32 = uint32_t(signed64);
  const uint32_t unsigned32 = uint32_t(sample);
  asm volatile("cvt.rn.f16.s32 %0,%1;" : "=h"(out.cols[0]) : "r"(signed32));
  asm volatile("cvt.rz.f16.s32 %0,%1;" : "=h"(out.cols[1]) : "r"(signed32));
  asm volatile("cvt.rm.f16.s32 %0,%1;" : "=h"(out.cols[2]) : "r"(signed32));
  asm volatile("cvt.rp.f16.s32 %0,%1;" : "=h"(out.cols[3]) : "r"(signed32));
#ifdef MUTANT
  asm volatile("cvt.rz.f16.u32 %0,%1;" : "=h"(out.cols[4]) : "r"(unsigned32));
#else
  asm volatile("cvt.rn.f16.u32 %0,%1;" : "=h"(out.cols[4]) : "r"(unsigned32));
#endif
  asm volatile("cvt.rz.f16.u32 %0,%1;" : "=h"(out.cols[5]) : "r"(unsigned32));
  asm volatile("cvt.rm.f16.u32 %0,%1;" : "=h"(out.cols[6]) : "r"(unsigned32));
  asm volatile("cvt.rp.f16.u32 %0,%1;" : "=h"(out.cols[7]) : "r"(unsigned32));
  asm volatile("cvt.rn.f16.s64 %0,%1;" : "=h"(out.cols[8]) : "l"(signed64));
  asm volatile("cvt.rz.f16.s64 %0,%1;" : "=h"(out.cols[9]) : "l"(signed64));
#ifdef MUTANT
  asm volatile("cvt.rp.f16.s64 %0,%1;" : "=h"(out.cols[10]) : "l"(signed64));
#else
  asm volatile("cvt.rm.f16.s64 %0,%1;" : "=h"(out.cols[10]) : "l"(signed64));
#endif
  asm volatile("cvt.rp.f16.s64 %0,%1;" : "=h"(out.cols[11]) : "l"(signed64));
  asm volatile("cvt.rn.f16.u64 %0,%1;" : "=h"(out.cols[12]) : "l"(sample));
  asm volatile("cvt.rz.f16.u64 %0,%1;" : "=h"(out.cols[13]) : "l"(sample));
  asm volatile("cvt.rm.f16.u64 %0,%1;" : "=h"(out.cols[14]) : "l"(sample));
  asm volatile("cvt.rp.f16.u64 %0,%1;" : "=h"(out.cols[15]) : "l"(sample));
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
