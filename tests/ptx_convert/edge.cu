// SPDX-License-Identifier: Apache-2.0
// Every FP32 NaN and dense FP64 values near the first FP32 normal.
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

using U = uint32_t;
using L = uint64_t;
struct Pair { L ftz, plain; };
struct Eight { U v[8]; };
static_assert(sizeof(Pair) == 16 && sizeof(Eight) == 32);

__device__ void expand(U bits, Pair& out) {
  float f;
  memcpy(&f, &bits, 4);
  double a, b;
  asm volatile("cvt.ftz.f64.f32 %0,%1;" : "=d"(a) : "f"(f));
  asm volatile("cvt.f64.f32 %0,%1;" : "=d"(b) : "f"(f));
  memcpy(&out.ftz, &a, 8);
  memcpy(&out.plain, &b, 8);
}

__device__ void contract(L bits, Eight& out) {
  double x;
  memcpy(&x, &bits, 8);
#define CVT(INDEX, OP) do { \
    float v; \
    asm volatile("cvt." OP ".f32.f64 %0,%1;" : "=f"(v) : "d"(x)); \
    memcpy(&out.v[INDEX], &v, 4); \
  } while (false)
  CVT(0, "rp.ftz"); CVT(1, "rm.ftz"); CVT(2, "rz.ftz"); CVT(3, "rn.ftz");
  CVT(4, "rp");     CVT(5, "rm");     CVT(6, "rz");     CVT(7, "rn");
#undef CVT
}

#ifdef __CUDACC__
__global__ void widen_all(const U* x, Pair* y) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  expand(x[i], y[i]);
}
__global__ void narrow_all(const L* x, Eight* y) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  contract(x[i], y[i]);
}
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#endif

static void save(const char* name, const void* p, size_t bytes) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(p, 1, bytes, f) != bytes || fclose(f)) std::exit(3);
}

template <class X, class Y>
static void replay(std::vector<X>& x, const char* seed, const char* result) {
  const U n = U(x.size());
  std::vector<Y> y(n);
  save(seed, x.data(), sizeof(X) * n);
#ifdef __CUDACC__
  X* a;
  Y* b;
  check(cudaMalloc(&a, n * sizeof(X)));
  check(cudaMalloc(&b, n * sizeof(Y)));
  check(cudaMemcpy(a, x.data(), n * sizeof(X), cudaMemcpyHostToDevice));
  if constexpr (sizeof(X) == 4) widen_all<<<n / 256, 256>>>(a, b);
  else narrow_all<<<n / 256, 256>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(y.data(), b, n * sizeof(Y), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  // These two pure scalar functions need no grid state.
  for (U i = 0; i < n; ++i) {
    if constexpr (sizeof(X) == 4) expand(x[i], y[i]);
    else contract(x[i], y[i]);
  }
#endif
  save(result, y.data(), sizeof(Y) * n);
}

int main() {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
#endif
  std::vector<U> x(1u << 24);
  for (U i = 0; i < x.size(); ++i)
    x[i] = 0x7f800000u | (i & 0x7fffffu) | ((i & 0x800000u) << 8);
  replay<U, Pair>(x, "expand.in", "expand.out");
  std::vector<L> y(1u << 19);
  for (U i = 0; i < y.size(); ++i) {
    const L j = i >> 4;
    const L edge = 0x3810000000000000ull;
    const L span = 1ull << 30;
    const L offsets[] = {j, span / 2 - 16384 + j, span - 16384 + j, span + j,
                         j * 32771 % span, span / 4 - 16384 + j, span / 2 + j, span * 2 + j};
    const U k = (i >> 1) & 7;
    const L value = k < 5 ? edge - offsets[k] : edge + offsets[k];
    y[i] = value | (L(i & 1) << 63);
  }
  replay<L, Eight>(y, "contract.in", "contract.out");
}
