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
alignas(128) static thread_local uint32_t scratch[2048];
#endif

using U = uint32_t;
using L = uint64_t;
constexpr U count = 1u << 24;

__global__ void sweep(const U* in, U* out) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  const float a = __uint_as_float(in[i * 3]);
  const float b = __uint_as_float(in[i * 3 + 1]);
  U* p = out + i * 12;
  float c;
  asm volatile("sqrt.approx.f32 %0,%1;" : "=f"(c) : "f"(a));
  p[0] = __float_as_uint(c);
  asm volatile("sqrt.approx.ftz.f32 %0,%1;" : "=f"(c) : "f"(a));
  p[1] = __float_as_uint(c);
  asm volatile("sqrt.approx.f32 %0,%1;" : "=f"(c) : "f"(b));
  p[2] = __float_as_uint(c);
  asm volatile("sqrt.approx.ftz.f32 %0,%1;" : "=f"(c) : "f"(b));
  p[3] = __float_as_uint(c);
  L w = L(in[i * 3 + 2]) << 32;
  L w2 = w | 0xffffffffu;
  double x, y, d;
  memcpy(&x, &w, 8);
  memcpy(&y, &w2, 8);
  asm volatile("rcp.approx.ftz.f64 %0,%1;" : "=d"(d) : "d"(x));
  memcpy(&w, &d, 8);
  p[4] = U(w >> 32);
  p[5] = U(w);
  asm volatile("rcp.approx.ftz.f64 %0,%1;" : "=d"(d) : "d"(y));
  memcpy(&w, &d, 8);
  p[6] = U(w >> 32);
  p[7] = U(w);
  asm volatile("rsqrt.approx.ftz.f64 %0,%1;" : "=d"(d) : "d"(x));
  memcpy(&w, &d, 8);
  p[8] = U(w >> 32);
  p[9] = U(w);
  asm volatile("rsqrt.approx.ftz.f64 %0,%1;" : "=d"(d) : "d"(y));
  memcpy(&w, &d, 8);
  p[10] = U(w >> 32);
  p[11] = U(w);
}
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(1);
  }
}
#endif
static void save(const char* path, const std::vector<U>& v) {
  FILE* f = fopen(path, "wb");
  if (!f || fwrite(v.data(), 4, v.size(), f) != v.size() || fclose(f)) std::exit(2);
}
int main() {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 3;
#else
  emu::shared_region(scratch, sizeof(scratch));
#endif
  constexpr U heads[] = {0, 1, 2, 1022, 1023, 1024, 2045, 2046, 2047, 2048, 2049, 3071, 3072, 4093, 4094, 4095};
  std::vector<U> in(count * 3), out(count * 12);
  for (U i = 0; i < count; ++i) {
    in[i * 3] = 0x3f800000u + i;
    in[i * 3 + 1] = (i & 0x7fffffu) | (i >> 23) << 31;
    in[i * 3 + 2] = (heads[i >> 20] << 20) | (i & 0xfffffu);
  }
  save("sweep.in", in);
#ifdef __CUDACC__
  U *x, *y;
  check(cudaMalloc(&x, in.size() * 4));
  check(cudaMalloc(&y, out.size() * 4));
  check(cudaMemcpy(x, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  sweep<<<count / 256, 256>>>(x, y);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#else
  emu::run_grid(count / 256, 256, 0, [&] { sweep(in.data(), out.data()); });
#endif
  save("sweep.out", out);
}
