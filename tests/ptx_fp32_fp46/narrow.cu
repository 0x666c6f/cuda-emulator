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

struct Row {
  uint32_t fp4, fp4_relu, e2m3, e2m3_relu, e3m2, e3m2_relu;
};
static_assert(sizeof(Row) == 24);
constexpr unsigned rows = 65536;

__device__ float from_bits(uint32_t word) {
  float out;
  memcpy(&out, &word, sizeof(out));
  return out;
}

__device__ float value(unsigned code, unsigned fraction_bits, unsigned bias) {
  const unsigned unit = 1u << fraction_bits;
  const unsigned exponent = code >> fraction_bits;
  const unsigned sig = (code & (unit - 1)) + (exponent ? unit : 0);
  const unsigned power = 127 + (exponent ? exponent : 1) - bias - fraction_bits;
  return static_cast<float>(sig) * from_bits(power << 23);
}

__device__ float sample(unsigned index) {
  // 3 formats x 32 boundary slots x 3 neighbors x 2 signs.
  if (index < 576) {
    const unsigned format = index / 192;
    const unsigned max_code = format == 0 ? 7 : 31;
    const unsigned frac = format == 0 ? 1 : format == 1 ? 3 : 2;
    const unsigned bias = format == 2 ? 3 : 1;
    const unsigned code = (index / 6) % 32;
    const float midpoint = code < max_code
        ? (value(code, frac, bias) + value(code + 1, frac, bias)) * 0.5f
        : value(max_code, frac, bias);
    uint32_t bits;
    memcpy(&bits, &midpoint, sizeof(bits));
    const auto neighbor = (index / 2) % 3;
    return from_bits((bits + neighbor - 1u) | ((index & 1u) << 31));
  }
  if (index < 588) {
    constexpr uint32_t specials[] = {
        0, 0x80000000u, 1, 0x80000001u, 0x007fffffu, 0x807fffffu,
        0x7f800000u, 0xff800000u, 0x7f800001u, 0xff800001u, 0x7fc01234u, 0xffc01234u,
    };
    return from_bits(specials[index - 576]);
  }
  uint32_t word = index ^ 0x413744a7u;
  word ^= word >> 16;
  word *= 0x7feb352du;
  word ^= word >> 15;
  word *= 0x846ca68bu;
  word ^= word >> 16;
  // Half the random words concentrate on the compact formats' useful range.
  if (index & 1u) word = (word & 0x87ffffffu) | 0x38000000u;
  return from_bits(word);
}

__device__ Row narrow(unsigned i) {
  const float high = sample((i * 40503u + 197u) & (rows - 1));
  const float low = sample(i);
  uint16_t fp4, fp4_relu, e2m3, e2m3_relu, e3m2, e3m2_relu;
  asm volatile("{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a,%1,%2; mov.b16 %0,{a,a}; }"
               : "=h"(fp4) : "f"(high), "f"(low));
  asm volatile("{ .reg .b8 a; cvt.rn.satfinite.relu.e2m1x2.f32 a,%1,%2; mov.b16 %0,{a,a}; }"
               : "=h"(fp4_relu) : "f"(high), "f"(low));
#ifdef MUTANT
  asm volatile("cvt.rn.satfinite.e2m3x2.f32 %0,%2,%1;" : "=h"(e2m3) : "f"(high), "f"(low));
#else
  asm volatile("cvt.rn.satfinite.e2m3x2.f32 %0,%1,%2;" : "=h"(e2m3) : "f"(high), "f"(low));
#endif
  asm volatile("cvt.rn.satfinite.relu.e2m3x2.f32 %0,%1,%2;" : "=h"(e2m3_relu) : "f"(high), "f"(low));
  asm volatile("cvt.rn.satfinite.e3m2x2.f32 %0,%1,%2;" : "=h"(e3m2) : "f"(high), "f"(low));
#ifdef MUTANT
  asm volatile("cvt.rn.satfinite.e3m2x2.f32 %0,%1,%2;" : "=h"(e3m2_relu) : "f"(high), "f"(low));
#else
  asm volatile("cvt.rn.satfinite.relu.e3m2x2.f32 %0,%1,%2;" : "=h"(e3m2_relu) : "f"(high), "f"(low));
#endif
  return {uint8_t(fp4), uint8_t(fp4_relu), e2m3, e2m3_relu, e3m2, e3m2_relu};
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
