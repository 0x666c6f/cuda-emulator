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

struct Row { uint32_t cols[12]; };
static_assert(sizeof(Row) == 48);
constexpr unsigned rows = 262144 + 128;
__device__ double from_bits(uint64_t word) {
  double out;
  memcpy(&out, &word, sizeof(out));
  return out;
}
__device__ double value(unsigned code, unsigned f, unsigned bias) {
  const unsigned unit = 1u << f;
  const unsigned field = code >> f;
  const unsigned sig = (code & (unit - 1)) + (field ? unit : 0);
  return double(sig) * from_bits(uint64_t(1023 + (field ? field : 1) - bias - f) << 52);
}
__device__ double sample(unsigned index, bool bf) {
  if (index >= 262144) {
    constexpr uint64_t edge[] = {
        0, 1, 2, 0x000fffffffffffffull, 0x0010000000000000ull,
        0x0010000000000001ull, 0x3fefffffffffffffull, 0x3ff0000000000000ull,
        0x3ff0000000000001ull, 0x7fefffffffffffffull, 0x7ff0000000000000ull,
        0x7ff0000000000001ull, 0x7ff0023456789abcull, 0x7ff7ffffffffffffull,
        0x7ff8000000000000ull, 0x7ff9876543210fedull,
    };
    return from_bits(edge[index & 15u] | (uint64_t((index >> 4) & 1u) << 63));
  }
  const unsigned f = bf ? 7 : 10, bias = bf ? 127 : 15;
  const unsigned code = index & 32767u;
  const unsigned infinity = (2 * bias + 1) << f;
  const uint64_t sign = uint64_t((index >> 15) & 1u) << 63;
  if (code >= infinity) return from_bits(sign | 0x7ff0000000000000ull |
                                        (uint64_t(code - infinity) << (52 - f)) |
                                        (code == infinity ? 0u : (index >> 16)));
  const unsigned phase = index >> 16;
  double x = value(code, f, bias);
  if (!phase) return sign ? -x : x;
  const double hi = code + 1 == infinity ? from_bits(uint64_t(1024 + bias) << 52)
                                          : value(code + 1, f, bias);
  x = (x + hi) * 0.5;
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return from_bits(sign | (bits + phase - 2u));
}
__device__ Row expand(unsigned i) {
  Row out{};
  const double fp = sample(i, false), bf = sample(i, true);
  uint16_t v0;
#ifdef MUTANT
  asm volatile("cvt.rz.f16.f64 %0,%1;" : "=h"(v0) : "d"(fp));
#else
  asm volatile("cvt.rn.f16.f64 %0,%1;" : "=h"(v0) : "d"(fp));
#endif
  out.cols[0] = v0;
  uint16_t v1;
  asm volatile("cvt.rz.f16.f64 %0,%1;" : "=h"(v1) : "d"(fp));
  out.cols[1] = v1;
  uint16_t v2;
  asm volatile("cvt.rm.f16.f64 %0,%1;" : "=h"(v2) : "d"(fp));
  out.cols[2] = v2;
  uint16_t v3;
  asm volatile("cvt.rp.f16.f64 %0,%1;" : "=h"(v3) : "d"(fp));
  out.cols[3] = v3;
  uint16_t v4;
  asm volatile("cvt.rn.bf16.f64 %0,%1;" : "=h"(v4) : "d"(bf));
  out.cols[4] = v4;
  uint16_t v5;
  asm volatile("cvt.rz.bf16.f64 %0,%1;" : "=h"(v5) : "d"(bf));
  out.cols[5] = v5;
  uint16_t v6;
  asm volatile("cvt.rm.bf16.f64 %0,%1;" : "=h"(v6) : "d"(bf));
  out.cols[6] = v6;
  uint16_t v7;
  asm volatile("cvt.rp.bf16.f64 %0,%1;" : "=h"(v7) : "d"(bf));
  out.cols[7] = v7;
  uint16_t v8;
  asm volatile("cvt.rn.sat.f16.f64 %0,%1;" : "=h"(v8) : "d"(fp));
  out.cols[8] = v8;
  uint16_t v9;
  asm volatile("cvt.rz.sat.f16.f64 %0,%1;" : "=h"(v9) : "d"(fp));
  out.cols[9] = v9;
  uint16_t v10;
  asm volatile("cvt.rm.sat.f16.f64 %0,%1;" : "=h"(v10) : "d"(fp));
  out.cols[10] = v10;
  uint16_t v11;
#ifdef MUTANT
  asm volatile("cvt.rp.f16.f64 %0,%1;" : "=h"(v11) : "d"(fp));
#else
  asm volatile("cvt.rp.sat.f16.f64 %0,%1;" : "=h"(v11) : "d"(fp));
#endif
  out.cols[11] = v11;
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
