// SPDX-License-Identifier: Apache-2.0
// Target the FTZ boundary for each mantissa of the first normal binade.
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
struct Inputs { U a, b, d; };
struct Encoded { U bits, error; };
constexpr U rows = 1u << 24;
static_assert(sizeof(Inputs) == 12 && sizeof(Encoded) == 8);

__device__ float as_float(U v) {
  float f;
  memcpy(&f, &v, 4);
  return f;
}

__device__ void put(Encoded& e, unsigned j, float f) {
  U v;
  memcpy(&v, &f, 4);
  // Only zero and the minimum normal, with either sign, can be stored.
  // This is an exact 2-bit representation only if error remains zero.
  e.error |= v & 0x7f7fffffu;
  e.bits |= (v >> 31 << 1 | (v >> 23 & 1)) << (2 * j);
}

__device__ Encoded evaluate(Inputs v) {
  Encoded e{};
  const float a = as_float(v.a), b = as_float(v.b), d = as_float(v.d);
  const float x = as_float(v.a + 0x00800000u);
  const float c = as_float((v.a & 0x80000000u) ^ 0x80800000u);
#define RUN(J, MODE) do { \
    float r; \
    asm volatile("mul." MODE ".ftz.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b)); \
    put(e, J, r); \
    asm volatile("fma." MODE ".ftz.f32 %0,%1,%2,%3;" : "=f"(r) : "f"(x), "f"(b), "f"(c)); \
    put(e, J+4, r); \
    asm volatile("mad." MODE ".ftz.f32 %0,%1,%2,%3;" : "=f"(r) : "f"(x), "f"(b), "f"(c)); \
    put(e, J+8, r); \
    asm volatile("div." MODE ".ftz.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(d)); \
    put(e, J+12, r); \
  } while (false)
  RUN(0, "rn"); RUN(1, "rz"); RUN(2, "rm"); RUN(3, "rp");
#undef RUN
  return e;
}

#ifdef __CUDACC__
__global__ void sweep(const Inputs* input, Encoded* output) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = evaluate(input[i]);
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

int main() {
  std::vector<Inputs> x(rows);
  std::vector<Encoded> y(rows);
  for (U i = 0; i < rows; ++i) {
    const U j = i >> 1;
    const U m = 0x00800000u + j;
    const U t = U(((1ull << 47) - 1) / m);
    x[i] = {m | (i << 31), 0x3e800000u + t, 0x3f800001u + j};
  }
  save("gap.in", x.data(), rows * sizeof(Inputs));
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Inputs* a;
  Encoded* b;
  check(cudaMalloc(&a, rows * sizeof(Inputs)));
  check(cudaMalloc(&b, rows * sizeof(Encoded)));
  check(cudaMemcpy(a, x.data(), rows * sizeof(Inputs), cudaMemcpyHostToDevice));
  sweep<<<rows / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(y.data(), b, rows * sizeof(Encoded), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  for (U i = 0; i < rows; ++i) y[i] = evaluate(x[i]);
#endif
  save("gap.out", y.data(), rows * sizeof(Encoded));
  U errors = 0;
  for (const Encoded& z : y) errors += z.error != 0;
  printf("%u out-of-domain tuples in %u\n", errors, rows);
  return errors ? 6 : 0;
}
