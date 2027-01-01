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
  uint64_t word;
  const uint64_t sign = uint64_t(i & 1u) << 63;
  if (i < 8192) {
    word = sign | ((uint64_t(i) >> 1) << 40);
  } else if (i < 40960) {
    const double edges[] = {0.5, 1.0, 1.5, 2.5, 127.5, 128.0, 255.5, 256.0,
                            32767.5, 32768.0, 65535.5, 65536.0,
                            0x1p-1022, 0x1p-1021, 126.5, 254.5};
    uint64_t center;
    const double edge = edges[(i >> 1) & 15u];
    memcpy(&center, &edge, sizeof(center));
    const int delta = int((i >> 5) & 1023u) - 512;
    word = sign | (center + uint64_t(delta));
  } else if (i < 49152) {
    word = sign | (0x7ff0000000000000ull + ((uint64_t(i % 8192u) >> 1) << 40));
  } else {
    const uint64_t mixed = (uint64_t(i) + 1) * 0x9e3779b97f4a7c15ull;
    word = mixed ^ (mixed >> 27);
  }
  double input;
  memcpy(&input, &word, sizeof(input));
#ifdef MUTANT
  asm volatile("cvt.rzi.s8.f64 %0,%1;" : "=h"(out.cols[0]) : "d"(input));
#else
  asm volatile("cvt.rni.s8.f64 %0,%1;" : "=h"(out.cols[0]) : "d"(input));
#endif
  asm volatile("cvt.rzi.s8.f64 %0,%1;" : "=h"(out.cols[1]) : "d"(input));
  asm volatile("cvt.rmi.s8.f64 %0,%1;" : "=h"(out.cols[2]) : "d"(input));
  asm volatile("cvt.rpi.s8.f64 %0,%1;" : "=h"(out.cols[3]) : "d"(input));
  asm volatile("cvt.rni.u8.f64 %0,%1;" : "=h"(out.cols[4]) : "d"(input));
  asm volatile("cvt.rzi.u8.f64 %0,%1;" : "=h"(out.cols[5]) : "d"(input));
  asm volatile("cvt.rmi.u8.f64 %0,%1;" : "=h"(out.cols[6]) : "d"(input));
  asm volatile("cvt.rpi.u8.f64 %0,%1;" : "=h"(out.cols[7]) : "d"(input));
#ifdef MUTANT
  const bool nan = (word & 0x7fffffffffffffffull) > 0x7ff0000000000000ull;
  const double sanitized = nan ? 0.0 : input;
  asm volatile("cvt.rni.s16.f64 %0,%1;" : "=h"(out.cols[8]) : "d"(sanitized));
#else
  asm volatile("cvt.rni.s16.f64 %0,%1;" : "=h"(out.cols[8]) : "d"(input));
#endif
  asm volatile("cvt.rzi.s16.f64 %0,%1;" : "=h"(out.cols[9]) : "d"(input));
  asm volatile("cvt.rmi.s16.f64 %0,%1;" : "=h"(out.cols[10]) : "d"(input));
  asm volatile("cvt.rpi.s16.f64 %0,%1;" : "=h"(out.cols[11]) : "d"(input));
  asm volatile("cvt.rni.u16.f64 %0,%1;" : "=h"(out.cols[12]) : "d"(input));
  asm volatile("cvt.rzi.u16.f64 %0,%1;" : "=h"(out.cols[13]) : "d"(input));
#ifdef MUTANT
  asm volatile("cvt.rpi.u16.f64 %0,%1;" : "=h"(out.cols[14]) : "d"(input));
#else
  asm volatile("cvt.rmi.u16.f64 %0,%1;" : "=h"(out.cols[14]) : "d"(input));
#endif
  asm volatile("cvt.rpi.u16.f64 %0,%1;" : "=h"(out.cols[15]) : "d"(input));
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
