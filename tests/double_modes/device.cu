// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "inputs.h"

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
__global__ void answer(const Input* in, uint64_t* out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= samples) return;
  const auto& a = in[i];
  evaluate(__longlong_as_double(a.d[0]), __longlong_as_double(a.d[1]),
           __longlong_as_double(a.d[2]), a.p, __uint_as_float(a.s[0]), out + i * columns);
}

// Count mismatches with exact bit construction for all three 32-bit domains.
__device__ uint64_t integer_bits(unsigned mag) {
  if (!mag) return 0;
  const unsigned top = 31 - __clz(mag);
  return (uint64_t(top + 1022) << 52) + (uint64_t(mag) << (52 - top));
}
__device__ uint64_t widened(unsigned w) {
  const uint64_t sign = uint64_t(w >> 31) << 63;
  const unsigned e = (w >> 23) & 255, f = w & 0x7fffff;
  if (e == 0) return sign | (f ? integer_bits(f) - (149ull << 52) : 0);
  if (e == 255) return sign | 0x7ff0000000000000ull | (uint64_t(f) << 29) | (f ? 1ull << 51 : 0);
  return sign | (uint64_t(e + 896) << 52) | (uint64_t(f) << 29);
}
__global__ void domain(unsigned base, unsigned long long* errors) {
  const unsigned w = base + blockIdx.x * blockDim.x + threadIdx.x;
  const bool neg = w >> 31;
  const uint64_t i = (uint64_t(neg) << 63) | integer_bits(neg ? 0u - w : w);
  const uint64_t u = integer_bits(w), f = widened(w);
  if (uint64_t(__double_as_longlong(int2double(int(w)))) != i) atomicAdd(errors, 1ull);
  if (uint64_t(__double_as_longlong(uint2double(w))) != u) atomicAdd(errors + 1, 1ull);
  if (uint64_t(__double_as_longlong(float2double(__uint_as_float(w)))) != f) atomicAdd(errors + 2, 1ull);
}

int main() {
  int n;
  check(cudaGetDeviceCount(&n));
  if (n != 1) return 2;
  cudaDeviceProp d{};
  check(cudaGetDeviceProperties(&d, 0));
  if (!std::strstr(d.name, "GB10") || d.major != 12 || d.minor != 1) return 3;
  std::vector<Input> inputs(samples);
  for (unsigned i = 0; i < samples; i++) inputs[i] = input(i);
  std::vector<uint64_t> output(samples * columns);
  Input* in;
  uint64_t* out;
  check(cudaMalloc(&in, samples * sizeof(Input)));
  check(cudaMalloc(&out, output.size() * sizeof(uint64_t)));
  check(cudaMemcpy(in, inputs.data(), samples * sizeof(Input), cudaMemcpyHostToDevice));
  answer<<<samples / 256, 256>>>(in, out);
  check(cudaGetLastError());
  check(cudaMemcpy(output.data(), out, output.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  check(cudaFree(in));
  check(cudaFree(out));
  unsigned long long errors[3], *counts;
  check(cudaMalloc(&counts, sizeof errors));
  check(cudaMemset(counts, 0, sizeof errors));
  for (unsigned b = 0; b < 64; b++) {
    domain<<<1u << 18, 256>>>(b << 26, counts);
    check(cudaGetLastError());
  }
  check(cudaMemcpy(errors, counts, sizeof errors, cudaMemcpyDeviceToHost));
  check(cudaFree(counts));
  std::fprintf(stderr, "GB10 CUDA %d full 32-bit domains int uint float mismatches %llu %llu %llu\n",
               CUDART_VERSION, errors[0], errors[1], errors[2]);
  if (std::fwrite(output.data(), sizeof(uint64_t), output.size(), stdout) != output.size() ||
      std::fflush(stdout)) return 4;
  return errors[0] || errors[1] || errors[2] ? 5 : 0;
}
