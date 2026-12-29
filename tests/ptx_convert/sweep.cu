// SPDX-License-Identifier: Apache-2.0
// Lossless run encoding in the last gap below the minimum normal FP32.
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
struct Tuple { U v[8]; };
struct Run { Tuple first, rest; U error; };
constexpr U rows = 1u << 19, step = 4096;
static_assert(sizeof(Run) == 68 && L(rows) * step == (1ull << 31));

__device__ Tuple narrow(L value) {
  double x;
  memcpy(&x, &value, 8);
  Tuple y;
#define CVT(J, MOD) do { \
    float v; \
    asm volatile("cvt." MOD ".f32.f64 %0,%1;" : "=f"(v) : "d"(x)); \
    memcpy(&y.v[J], &v, 4); \
  } while (false)
  CVT(0, "rn.ftz");     CVT(1, "rz.ftz");     CVT(2, "rm.ftz");     CVT(3, "rp.ftz");
  CVT(4, "rn.ftz.sat"); CVT(5, "rz.ftz.sat"); CVT(6, "rm.ftz.sat"); CVT(7, "rp.ftz.sat");
#undef CVT
  return y;
}

__device__ Run pack(L top, bool full) {
  Run z{narrow(top), narrow(top - 1), 0};
  // Every interior tuple has to equal the second one. A single bit in
  // any position makes the run invalid. There is no cancellation.
  for (U j = full ? 2 : step / 2; j < step; j += full ? 1 : step / 2 - 1) {
    const Tuple t = narrow(top - j);
    for (U k = 0; k < 8; ++k) z.error |= t.v[k] ^ z.rest.v[k];
  }
  return z;
}

#ifdef __CUDACC__
__global__ void sweep(const L* input, Run* output) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = pack(input[i], true);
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

int main(int argc, char** argv) {
  std::vector<L> x(rows);
  std::vector<Run> y(rows);
  for (U i = 0; i < rows; ++i)
    x[i] = (L(i & 1) << 63) | (0x3810000000000000ull - L(i >> 1) * step);
  save("sweep.in", x.data(), rows * sizeof(L));
#ifdef __CUDACC__
  if (argc != 1) return 1;
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  L* a;
  Run* b;
  check(cudaMalloc(&a, rows * sizeof(L)));
  check(cudaMalloc(&b, rows * sizeof(Run)));
  check(cudaMemcpy(a, x.data(), rows * sizeof(L), cudaMemcpyHostToDevice));
  sweep<<<rows / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(y.data(), b, rows * sizeof(Run), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  const bool full = argc == 2 && !strcmp(argv[1], "--full");
  if (argc != 1 && !full) return 1;
  for (U i = 0; i < rows; ++i) y[i] = pack(x[i], full);
#endif
  save("sweep.out", y.data(), rows * sizeof(Run));
  U errors = 0;
  for (const Run& z : y) errors += z.error != 0;
  printf("%u invalid runs in %u\n", errors, rows);
  return errors ? 6 : 0;
}
