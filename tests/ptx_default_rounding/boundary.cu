// SPDX-License-Identifier: Apache-2.0
// Unqualified products and sums that meet across an asm statement boundary.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// a*b is just below 1, so a separately rounded product is 1 and the sum with -1 is 0.
// One kernel per case keeps ptxas from sharing a product between cases.
__global__ void cxx_product_asm_sum(volatile const uint32_t* in, uint64_t* out) {
  const float a = as<float>(in[0]), b = as<float>(in[1]), c = as<float>(in[2]);
  const float p = a * b;
  float v;
  asm volatile("add.f32 %0, %1, %2;" : "=f"(v) : "f"(p), "f"(c));
  out[0] = as<uint32_t>(v);
}
__global__ void asm_product_cxx_sum(volatile const uint32_t* in, uint64_t* out) {
  const float a = as<float>(in[0]), b = as<float>(in[1]), c = as<float>(in[2]);
  float t;
  asm volatile("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(a), "f"(b));
  out[0] = as<uint32_t>(t + c);
}
__global__ void split_asm(volatile const uint32_t* in, uint64_t* out) {
  const float a = as<float>(in[0]), b = as<float>(in[1]), c = as<float>(in[2]);
  float t, v;
  asm volatile("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(a), "f"(b));
  asm volatile("add.f32 %0, %1, %2;" : "=f"(v) : "f"(t), "f"(c));
  out[0] = as<uint32_t>(v);
}
__global__ void cxx_product_asm_sum64(volatile const uint64_t* in, uint64_t* out) {
  const double a = as<double>(in[0]), b = as<double>(in[1]), c = as<double>(in[2]);
  const double p = a * b;
  double v;
  asm volatile("add.f64 %0, %1, %2;" : "=d"(v) : "d"(p), "d"(c));
  out[0] = as<uint64_t>(v);
}
__global__ void explicit_rn(volatile const uint32_t* in, uint64_t* out) {
  const float a = as<float>(in[0]), b = as<float>(in[1]), c = as<float>(in[2]);
  float t, v;
  asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(a), "f"(b));
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(t), "f"(c));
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

int main() {
  uint32_t in32[] = {0x3f800001u, 0x3f7ffffeu, 0xbf800000u};
  uint64_t in64[] = {0x3ff0000000000001ull, 0x3feffffffffffffeull, 0xbff0000000000000ull};
  uint64_t out[5] = {};
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
  alignas(128) static thread_local uint32_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x) return;
    cxx_product_asm_sum(in32, &out[0]);
    asm_product_cxx_sum(in32, &out[1]);
    split_asm(in32, &out[2]);
    cxx_product_asm_sum64(in64, &out[3]);
    explicit_rn(in32, &out[4]);
  });
#else
  cudaDeviceProp property{};
  checked(cudaGetDeviceProperties(&property, 0));
  if (!strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 4;
  uint32_t* a;
  uint64_t *w, *d;
  checked(cudaMalloc(&a, sizeof in32));
  checked(cudaMalloc(&w, sizeof in64));
  checked(cudaMalloc(&d, sizeof out));
  checked(cudaMemcpy(a, in32, sizeof in32, cudaMemcpyHostToDevice));
  checked(cudaMemcpy(w, in64, sizeof in64, cudaMemcpyHostToDevice));
  cxx_product_asm_sum<<<1, 1>>>(a, d + 0);
  asm_product_cxx_sum<<<1, 1>>>(a, d + 1);
  split_asm<<<1, 1>>>(a, d + 2);
  cxx_product_asm_sum64<<<1, 1>>>(w, d + 3);
  explicit_rn<<<1, 1>>>(a, d + 4);
  checked(cudaGetLastError());
  checked(cudaMemcpy(out, d, sizeof out, cudaMemcpyDeviceToHost));
#endif
  printf("boundary %08llx %08llx %08llx %016llx %08llx\n",
         static_cast<unsigned long long>(out[0]), static_cast<unsigned long long>(out[1]),
         static_cast<unsigned long long>(out[2]), static_cast<unsigned long long>(out[3]),
         static_cast<unsigned long long>(out[4]));
  return 0;
}
