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
  uint64_t bytes, halfwords, words, four_halves, immediate_byte,
           immediate_halves, immediate_words, immediate_four;
};
static_assert(sizeof(Row) == 64);
constexpr unsigned rows = 65536;

__device__ Row pack(unsigned i) {
  const uint16_t half = uint16_t(i * 40503u + 197u);
  const uint32_t word = (i << 16) | half;
  const uint32_t fbits = word ^ 0x7f800000u;
  float fp;
  memcpy(&fp, &fbits, sizeof(fp));
  constexpr int negative = -65537;
  uint16_t bytes, immediate_byte;
  uint32_t halfwords, immediate_halves;
  uint64_t words, four_halves, immediate_words, immediate_four;
#ifdef MUTANT
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; mov.b16 %0,{0x180,a}; }"
               : "=h"(bytes) : "h"(half));
#else
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a,b},%1; mov.b16 %0,{a,0x180}; }"
               : "=h"(bytes) : "h"(half));
#endif
  asm volatile("mov.b32 %0,{%1,%2};" : "=r"(halfwords) : "h"(half), "n"(negative));
  asm volatile("mov.b64 %0,{%1,0f80000000};" : "=l"(words) : "f"(fp));
  asm volatile("mov.b64 %0,{%1,0b10,0777,-257};" : "=l"(four_halves) : "h"(half));
  asm volatile("mov.b16 %0,{-257,+010};" : "=h"(immediate_byte));
  asm volatile("mov.b32 %0,{65536U,0x12345};" : "=r"(immediate_halves));
  asm volatile("mov.b64 %0,{0f00000001,0f7fc12345};" : "=l"(immediate_words));
  asm volatile("mov.b64 %0,{0xffffffffffffffffU,0x10000,0B10,-1};" : "=l"(immediate_four));
  return {bytes, halfwords, words, four_halves, immediate_byte,
          immediate_halves, immediate_words, immediate_four};
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = pack(i);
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
  for (unsigned i = 0; i < rows; ++i) out[i] = pack(i);
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
