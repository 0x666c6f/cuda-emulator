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

constexpr unsigned rows = 131072, forms = 9;
struct Row { uint64_t bits[forms]; };
static_assert(sizeof(Row) == forms * sizeof(uint64_t));

template<class To, class From>
__device__ To as(From x) {
  static_assert(sizeof(To) == sizeof(x));
  To out;
  memcpy(&out, &x, sizeof(x));
  return out;
}

__device__ uint64_t mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

template<class U, unsigned Fraction>
__device__ U sample(unsigned i) {
  constexpr U unit = U(1) << Fraction;
  constexpr U sign = U(1) << (sizeof(U) * 8 - 1);
  constexpr U inf = sign - unit;
  constexpr U one = (inf >> 1) & ~(unit - 1);
  constexpr U edges[] = {0, 1, unit - 1, unit, unit + 1, one - 1, one, one + 1,
                         inf - 1, inf, inf + 1, inf + unit / 2, sign - 1};
  if (i < 26) return (i & 1 ? sign : 0) | edges[i / 2];
  const U bits = static_cast<U>(mix(i + sizeof(U) * 131072u));
  if (i < 4096) return bits & (sign | (unit - 1));
  if (i < 8192) return bits | inf;
  return bits;
}

__device__ Row narrow(unsigned i) {
  const uint16_t half = static_cast<uint16_t>(i);
  const uint16_t bf = static_cast<uint16_t>(i * 40503u + 197u);
  const float single = as<float>(sample<uint32_t, 23>(i));
  const double wide = as<double>(sample<uint64_t, 52>(i));
  Row out;
  {
    uint16_t value;
    asm volatile("cvt.f16.f16 %0,%1;" : "=h"(value) : "h"(half));
    out.bits[0] = as<uint16_t>(value);
  }
  {
    uint16_t value;
    asm volatile("cvt.sat.f16.f16 %0,%1;" : "=h"(value) : "h"(half));
    out.bits[1] = as<uint16_t>(value);
  }
  {
    uint16_t value;
    asm volatile("cvt.bf16.bf16 %0,%1;" : "=h"(value) : "h"(bf));
    out.bits[2] = as<uint16_t>(value);
  }
  {
    float value;
#ifdef __CUDACC__
    asm volatile("cvt.f32.f32 %0,%1;" : "=f"(value) : "f"(single));
#else
    value = single;
#endif
    out.bits[3] = as<uint32_t>(value);
  }
  {
    float value;
#ifdef MUTANT
#ifdef __CUDACC__
    asm volatile("cvt.f32.f32 %0,%1;" : "=f"(value) : "f"(single));
#else
    value = single;
#endif
#else
    asm volatile("cvt.ftz.f32.f32 %0,%1;" : "=f"(value) : "f"(single));
#endif
    out.bits[4] = as<uint32_t>(value);
  }
  {
    float value;
    asm volatile("cvt.sat.f32.f32 %0,%1;" : "=f"(value) : "f"(single));
    out.bits[5] = as<uint32_t>(value);
  }
  {
    float value;
    asm volatile("cvt.ftz.sat.f32.f32 %0,%1;" : "=f"(value) : "f"(single));
    out.bits[6] = as<uint32_t>(value);
  }
  {
    double value;
#ifdef __CUDACC__
    asm volatile("cvt.f64.f64 %0,%1;" : "=d"(value) : "d"(wide));
#else
    value = wide;
#endif
    out.bits[7] = as<uint64_t>(value);
  }
  {
    double value;
    asm volatile("cvt.sat.f64.f64 %0,%1;" : "=d"(value) : "d"(wide));
    out.bits[8] = as<uint64_t>(value);
  }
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
