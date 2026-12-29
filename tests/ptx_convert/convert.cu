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
#include "counts.h"

using U = uint32_t;
using L = uint64_t;
struct Inputs { U r, f; L l, d; };
static_assert(sizeof(Inputs) == 24);
constexpr U rows = 4 * 65536;

template <class To, class From>
__device__ To raw(From x) {
  static_assert(sizeof(To) == sizeof(x));
  To v;
  memcpy(&v, &x, sizeof(v));
  return v;
}

template <class T>
__device__ void put(U*& p, T v) {
  static_assert(sizeof(v) == 4 || sizeof(v) == 8);
  if constexpr (sizeof(v) == 4) {
    *p++ = raw<U>(v);
  } else {
    L bits = raw<L>(v);
    *p++ = U(bits);
    *p++ = U(bits >> 32);
  }
}

__global__ void convert(const Inputs* input, U* output) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  const Inputs x = input[i];
  const U r = x.r;
  const L l = x.l;
  const float f = raw<float>(x.f);
  const double d = raw<double>(x.d);
#if defined(__CUDACC__) && defined(NATIVE)
  U* p = output + i * native_width;
#include "native.inc"
#else
  U* p = output + i * width;
#include "convert.inc"
#endif
}

static L step(L& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return seed;
}

// Widen an exact finite dyadic (2^23 + fraction) * 2^(e-23).
static L binade(int e, U fraction, bool neg) {
  return (L(neg) << 63) | (L(e + 1023) << 52) | (L(fraction & 0x7fffff) << 29);
}

static Inputs sample(U i, L& seed) {
  const U j = i & 0xffff, group = i >> 16;
  Inputs x{U(step(seed)), U(step(seed)), step(seed), step(seed)};
  if (group == 0) {
    x.f = j << 16;
    x.d = L(j) << 48;
    x.r = j << 16;
    x.l = L(j) << 48;
  } else if (group == 1) {
    // At, below and above the halfway point when rounding to FP32.
    // Include the FP32 overflow and gradual underflow boundaries.
    constexpr int exponents[] = {-151, -150, -149, -148, -128, -127, -126, -1,
                                 0, 1, 23, 24, 31, 63, 126, 127};
    const int e = exponents[(j >> 1) & 15];
    const int cut = (e < -126 ? -126 : e) - e;
    const U f = (j & 0x40) ? (j >> 7) & 127 : 0x7fffff - ((j >> 7) & 127);
    x.d = (binade(e, f, j & 1) & ~((L(1) << (29 + cut)) - 1)) + (L(1) << (28 + cut)) + int((j >> 5) % 3) - 1;
    if (e == -150) x.d = binade(e, 0, j & 1) + int((j >> 5) % 3) - 1;
    if (e == -151) x.d = binade(e, f, j & 1);
    x.f = (j << 16) | (j & 1 ? 1u : 0xffffu);
    x.r = (1u << (j & 31)) + U((j >> 5) % 129u) - 64u;
    x.l = (L(1) << (j & 63)) + L((j >> 6) % 129u) - 64u;
  } else if (group == 2) {
    // Signed near-integers and the conversion limits for all four integers.
    constexpr int exponents[] = {-2, -1, 0, 1, 10, 22, 23, 24, 30, 31, 32, 52, 53, 62, 63, 64};
    const int e = exponents[(j >> 1) & 15];
    const U pattern = (j >> 5) & 7;
    const int delta = int(j % 7) - 3;
    const U frac = pattern == 0 ? 0u : pattern == 1 ? 0x7fffffu : x.f & 0x7fffffu;
    x.f = ((j & 1) << 31) | (U(e + 127) << 23) | frac;
    x.d = binade(e, frac, j & 1);
    if (pattern >= 4 && e == -1) {
      x.f &= 0xff800000u;
      x.d = binade(e, 0, j & 1);
    } else if (pattern >= 4 && e < 23 && e >= 0) {
      x.f = (x.f & ~((1u << (23 - e)) - 1)) | (1u << (22 - e));
      x.d = (x.d & ~((L(1) << (52 - e)) - 1)) | (L(1) << (51 - e));
    }
    x.f += delta;
    x.d += delta;
    if (pattern == 2) {
      x.f = (x.f & 0x807fffffu) | (j & 2 ? 0x7f800000u : 0u);
      x.d = (x.d & 0x800fffffffffffffull) | (j & 2 ? 0x7ff0000000000000ull : 0ull);
    }
    const U cut = 1u + (j & 7);
    x.r = (x.r & ~((1u << cut) - 1)) + (1u << (cut - 1)) + delta;
    const U by = 1u + (j % 40);
    x.l = (x.l & ~((L(1) << by) - 1)) + (L(1) << (by - 1)) + delta;
  }
  return x;
}

static void save(const char* name, const void* p, size_t bytes) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(p, 1, bytes, f) != bytes || fclose(f)) std::exit(3);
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
  std::vector<Inputs> x(rows);
  L seed = 0x721bf43d05412469ull;
  for (U i = 0; i < rows; ++i) x[i] = sample(i, seed);
#if defined(__CUDACC__) && defined(NATIVE)
  std::vector<U> y(rows * native_width);
  const char* in = "native.in";
  const char* out = "native.out";
#else
  std::vector<U> y(rows * width);
  const char* in = "convert.in";
  const char* out = "convert.out";
#endif
  const size_t ins = x.size() * sizeof(Inputs), outs = y.size() * sizeof(U);
  save(in, x.data(), ins);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Inputs* a;
  U* b;
  check(cudaMalloc(&a, ins));
  check(cudaMalloc(&b, outs));
  check(cudaMemcpy(a, x.data(), ins, cudaMemcpyHostToDevice));
  convert<<<rows / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(y.data(), b, outs, cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(rows / 128, 128, 0, [&] { convert(x.data(), y.data()); });
#endif
  save(out, y.data(), outs);
  printf("%zu output words\n", y.size());
}
