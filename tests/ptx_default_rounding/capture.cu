// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
#include "cuda_builtins.h"
#include "ptx_traps.h"
#else
#include <cuda_runtime.h>
#endif

template<class To, class From>
__device__ To as(From x) {
  static_assert(sizeof(To) == sizeof(From));
  To out;
  memcpy(&out, &x, sizeof(x));
  return out;
}

constexpr unsigned rows = 65536, forms = 21;
uint64_t mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
uint32_t word32(unsigned i, unsigned side) {
  const uint32_t edge[] = {
    0, 0x80000000u, 1, 0x80000001u, 0x007fffffu, 0x00800000u,
    0x80800000u, 0x33800000u, 0x3f7fffffu, 0x3f800000u, 0x3f800001u,
    0xbf800000u, 0x3f000000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
    0x7fa00031u, 0xffc08900u,
  };
  if (i < 361) return edge[side ? i % 19 : i / 19];
  return uint32_t(mix(uint64_t(i) * 2 + side));
}
uint64_t word64(unsigned i, unsigned side) {
  const uint64_t edge[] = {
    0, 1ull<<63, 1, (1ull<<63)|1, 0x000fffffffffffffull,
    0x0010000000000000ull, 0x8010000000000000ull, 0x3ca0000000000000ull,
    0x3fefffffffffffffull, 0x3ff0000000000000ull, 0x3ff0000000000001ull,
    0xbff0000000000000ull, 0x3fe0000000000000ull, 0x7fefffffffffffffull,
    0xffefffffffffffffull, 0x7ff0000000000000ull, 0xfff0000000000000ull,
    0x7ff0000000000031ull, 0xfff8000000008900ull,
  };
  // Two distinct NaNs have no single payload ordering across assemblers.
  if (i < 361) {
    if (i / 19 >= 17 && i % 19 >= 17 && side) return edge[i / 19];
    return edge[side ? i % 19 : i / 19];
  }
  const auto v = mix(uint64_t(i) * 2 + side + rows*2);
  if ((v & 0x7fffffffffffffffull) > 0x7ff0000000000000ull)
    return 0x3ff0000000000000ull;
  return v;
}
uint64_t pair(unsigned i, unsigned side) {
  return uint64_t(word32((i + 123) % rows, side)) << 32 | word32(i, side);
}
struct Words {
  uint64_t scalar, wide, packed;
};
struct Row {
  Words operands[2];
};
static_assert(sizeof(Row) == 6*sizeof(uint64_t));

__global__ void panel(const Row* inputs, uint64_t* dst) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto& in = inputs[i].operands;
  unsigned pos = i * forms;
#include "forms.inc"
}

// Choose a*b just below 1. Its separately rounded result is 1.
__global__ void contraction(volatile const uint32_t* in, uint64_t* out) {
  const auto a = as<float>(in[0]), b = as<float>(in[1]), c = as<float>(in[2]);
  float v;
  asm volatile("{ .reg .f32 t; mul.f32 t,%1,%2; add.f32 %0,t,%3; }"
                : "=f"(v) : "f"(a), "f"(b), "f"(c));
  out[0] = as<uint32_t>(v);
}
#ifndef CUDA_EMULATOR_TRANSLATE_PTX
static void checked(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#endif
static void save(const char* path, const void* data, size_t count) {
  auto* file = fopen(path, "wb");
  if (!file || fwrite(data, 1, count, file) != count || fclose(file)) std::exit(3);
}

int main(int argc, char**) {
  std::vector<Row> inputs(rows);
  for (unsigned i = 0; i < rows; ++i)
    for (unsigned side = 0; side < 2; ++side)
      inputs[i].operands[side] = {word32(i, side), word64(i, side), pair(i, side)};
  std::vector<uint64_t> output(rows * forms);
  uint32_t input[] = {0x3f800001u, 0x3f7ffffeu, 0xbf800000u};
  uint64_t contract = 0;
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
  alignas(128) static thread_local uint32_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  if (argc == 1) emu::run_grid(rows / 128, 128, 0, [&] { panel(inputs.data(), output.data()); });
  emu::run_grid(1, 32, 0, [&] { if (threadIdx.x == 0) contraction(input, &contract); });
#else
  cudaDeviceProp property{};
  checked(cudaGetDeviceProperties(&property, 0));
  printf("%s sm_%d%d runtime %d\n", property.name, property.major, property.minor, CUDART_VERSION);
  if (!strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 4;
  Row* x;
  uint64_t *d, *c;
  checked(cudaMalloc(&x, inputs.size() * sizeof(Row)));
  checked(cudaMemcpy(x, inputs.data(), inputs.size() * sizeof(Row), cudaMemcpyHostToDevice));
  uint32_t *a;
  checked(cudaMalloc(&d, output.size()*8));
  checked(cudaMalloc(&c, 8));
  checked(cudaMalloc(&a, sizeof input));
  checked(cudaMemcpy(a,input,sizeof input,cudaMemcpyHostToDevice));
  if (argc == 1) panel<<<rows / 128, 128>>>(x, d);
  contraction<<<1, 1>>>(a, c);
  checked(cudaGetLastError());
  if (argc == 1) checked(cudaMemcpy(output.data(),d,output.size()*8,cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(&contract,c,8,cudaMemcpyDeviceToHost));
  checked(cudaFree(d));
  checked(cudaFree(x));
  checked(cudaFree(c));
  checked(cudaFree(a));
#endif
  printf("contraction %08llx\n", static_cast<unsigned long long>(contract));
  if (argc != 1) return 0;
  save("rounding.in", inputs.data(), inputs.size() * sizeof(Row));
  save("rounding.out", output.data(), output.size() * sizeof(uint64_t));
  return contract != 0;
}
