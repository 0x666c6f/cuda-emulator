// SPDX-License-Identifier: Apache-2.0
// Compile as ordinary C++ for CTest or as CUDA for an independent capture.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define ON_DEVICE __device__
#else
#define CUDA_EMU_FLOAT_BITS
#define CUDA_EMU_SATURATEF
#include "cuda_builtins.h"
#define ON_DEVICE
#endif

struct Input {
  float f;
  int hi, lo;
  uint32_t reserved;
  double d;
};
struct Output {
  int as_int;
  float clamped;
  long long as_longlong;
  int high, low;
  double joined;
};
static_assert(sizeof(Input) == 24 && sizeof(Output) == 32);
constexpr unsigned count = 131072;

ON_DEVICE Output evaluate(Input a) {
  return {__float_as_int(a.f), __saturatef(a.f), __double_as_longlong(a.d),
          __double2hiint(a.d), __double2loint(a.d), __hiloint2double(a.hi, a.lo)};
}

#ifdef __CUDACC__
__global__ void run(const Input* in, Output* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = evaluate(in[i]);
}
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(5);
  }
}
#else
#include <type_traits>
static_assert(std::is_same_v<decltype(&__float_as_int), int (*)(float)>);
static_assert(std::is_same_v<decltype(&__saturatef), float (*)(float)>);
static_assert(std::is_same_v<decltype(&__double_as_longlong), long long (*)(double)>);
static_assert(std::is_same_v<decltype(&__double2hiint), int (*)(double)>);
static_assert(std::is_same_v<decltype(&__double2loint), int (*)(double)>);
static_assert(std::is_same_v<decltype(&__hiloint2double), double (*)(int, int)>);
#endif

int main() {
  std::vector<Input> inputs(count);
  std::vector<Output> outputs(count);
  if (std::fread(inputs.data(), sizeof(Input), count, stdin) != count ||
      std::getc(stdin) != EOF || std::ferror(stdin)) return 2;
#ifdef __CUDACC__
  int n;
  check(cudaGetDeviceCount(&n));
  if (n != 1) return 3;
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  std::fprintf(stderr, "GB10 sm_%d%d runtime=%d\n", p.major, p.minor, CUDART_VERSION);
  Input* a;
  Output* b;
  check(cudaMalloc(&a, count * sizeof(Input)));
  check(cudaMalloc(&b, count * sizeof(Output)));
  check(cudaMemcpy(a, inputs.data(), count * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemset(b, 0xa5, count * sizeof(Output)));
  run<<<count / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(outputs.data(), b, count * sizeof(Output), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  for (unsigned i = 0; i < count; ++i) outputs[i] = evaluate(inputs[i]);
#endif
  return std::fwrite(outputs.data(), sizeof(Output), count, stdout) != count || std::fflush(stdout);
}
