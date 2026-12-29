// SPDX-License-Identifier: Apache-2.0
// Holdout. Reverse FP64 NaN operand order and check the same operation
// on read/write registers. Include a separate FP32 max(x, +0) comparison.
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
struct Inputs { L a, b; U c, d; };
struct Results {
  L lo, hi, rlo, rhi, in_place_lo, in_place_hi;
  U above, below, pair0, pair1;
};
static_assert(sizeof(Inputs) == 24 && sizeof(Results) == 64);
constexpr U count = 1u << 20;

__global__ void holdout(const Inputs* src, Results* out) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  double a, b, x, y;
  float c, d, positive, negative, lo, hi, zero = 0.0f;
  memcpy(&a, &src[i].a, 8);
  memcpy(&b, &src[i].b, 8);
  memcpy(&c, &src[i].c, 4);
  memcpy(&d, &src[i].d, 4);
  asm volatile("min.f64 %0,%1,%2;" : "=d"(x) : "d"(a), "d"(b));
  asm volatile("max.f64 %0,%1,%2;" : "=d"(y) : "d"(a), "d"(b));
  memcpy(&out[i].lo, &x, 8);
  memcpy(&out[i].hi, &y, 8);
  asm volatile("min.f64 %0,%1,%2;" : "=d"(x) : "d"(b), "d"(a));
  asm volatile("max.f64 %0,%1,%2;" : "=d"(y) : "d"(b), "d"(a));
  memcpy(&out[i].rlo, &x, 8);
  memcpy(&out[i].rhi, &y, 8);
  x = a;
  y = b;
  asm volatile("min.f64 %0,%0,%1;" : "+d"(x) : "d"(b));
  asm volatile("max.f64 %0,%0,%1;" : "+d"(y) : "d"(a));
  memcpy(&out[i].in_place_lo, &x, 8);
  memcpy(&out[i].in_place_hi, &y, 8);
  asm volatile("max.f32 %0,%1,%2;" : "=f"(positive) : "f"(c), "f"(zero));
  asm volatile("min.f32 %0,%1,%2;" : "=f"(negative) : "f"(zero), "f"(c));
  asm volatile("min.f32 %0,%1,%2;" : "=f"(lo) : "f"(c), "f"(d));
  asm volatile("max.f32 %0,%1,%2;" : "=f"(hi) : "f"(d), "f"(c));
  memcpy(&out[i].above, &positive, 4);
  memcpy(&out[i].below, &negative, 4);
  memcpy(&out[i].pair0, &lo, 4);
  memcpy(&out[i].pair1, &hi, 4);
}

static L mix(L x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

template <class T>
static void save(const char* name, const std::vector<T>& data) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || fclose(f)) std::exit(3);
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#endif

int main() {
  std::vector<Inputs> src(count);
  std::vector<Results> dst(count);
  for (U i = 0; i < count; ++i) {
    const L a = mix(2ull*i + 17), b = mix(2ull*i + 18);
    // Rotate both signs and quiet flags separately, force nonempty payloads.
    constexpr L payload = (1ull << 51) - 1;
    auto nan = [=](L v, U flags) {
      return (v & payload) | (L(flags & 1) << 63) | (L((flags >> 1) & 1) << 51) | 0x7ff0000000000001ull;
    };
    src[i].a = nan(a, i);
    src[i].b = nan(b, i >> 2);
    src[i].c = i < 65536 ? i << 16 : U(a) | 0x7f800001u;
    src[i].d = U(b) | 0x7f800001u;
  }
  save("holdout.in", src);
  const size_t ins = count * sizeof(Inputs), outs = count * sizeof(Results);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Inputs* a;
  Results* b;
  check(cudaMalloc(&a, ins));
  check(cudaMalloc(&b, outs));
  check(cudaMemcpy(a, src.data(), ins, cudaMemcpyHostToDevice));
  holdout<<<count / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(dst.data(), b, outs, cudaMemcpyDeviceToHost));
  check(cudaFree(a));
  check(cudaFree(b));
#else
  (void)ins;
  (void)outs;
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(count / 128, 128, 0, [&] { holdout(src.data(), dst.data()); });
#endif
  save("holdout.out", dst);
}
