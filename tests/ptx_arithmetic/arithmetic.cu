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
struct Inputs { L l[3], d[3]; };
constexpr U rows = 4 * 65536;
static_assert(sizeof(Inputs) == 48);

template <class To, class From>
__device__ To raw(From x) {
  static_assert(sizeof(To) == sizeof(x));
  To v;
  memcpy(&v, &x, sizeof(v));
  return v;
}

template <class T>
__device__ void put(U*& p, T v) {
  if constexpr (sizeof(T) == 4) {
    *p++ = raw<U>(v);
  } else {
    const L bits = raw<L>(v);
    *p++ = U(bits);
    *p++ = U(bits >> 32);
  }
}

#if defined(__CUDACC__) && defined(NATIVE)
constexpr U stride = native_width;
constexpr const char* stem = "native";
#elif defined(COMBINATION)
constexpr U stride = combo_width;
#ifdef LOAD_ORDER
constexpr const char* stem = "ordered";
#else
constexpr const char* stem = "plain";
#endif
#elif defined(QUOTIENT)
constexpr U stride = 8;
constexpr const char* stem = "quotient";
#else
constexpr U stride = width;
constexpr const char* stem = "arithmetic";
#endif

__global__ void arithmetic(const Inputs* input, U* output) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef LOAD_ORDER
  const volatile Inputs* in = input + i;
  const double d0 = raw<double>(in->d[0]), d1 = raw<double>(in->d[1]), d2 = raw<double>(in->d[2]);
#else
  const Inputs v = input[i];
  const double d0 = raw<double>(v.d[0]), d1 = raw<double>(v.d[1]), d2 = raw<double>(v.d[2]);
#endif
  U* p = output + i * stride;
#if defined(__CUDACC__) && defined(NATIVE)
#include "native.inc"
#elif defined(COMBINATION)
#include "combination.inc"
#elif defined(QUOTIENT)
#include "quotient.inc"
#else
  const L l0 = v.l[0], l1 = v.l[1], l2 = v.l[2];
  const float f0 = raw<float>(U(l0)), f1 = raw<float>(U(l1)), f2 = raw<float>(U(l2));
#include "arithmetic.inc"
#endif
}

static L step(L& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return seed;
}

static U choose(U j, U k) {
  return ((j * (2 * k + 1) + 0x9249 * k) & 0xffffu) << 16;
}

static Inputs sample(U i, L& seed, bool collide, bool equal) {
  constexpr U f[] = {0, 0x80000000u, 1, 0x80000001u, 0x7fffff, 0x807fffff, 0x800000, 0x80800000,
                     0x3f800000, 0xbf800000, 0x3f000000, 0xbf000000, 0x3f7fffff, 0x3f800001, 0x40000000,
                     0x33800000, 0xb3800000, 0x33000000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
                     0x7f800001, 0xff800008, 0x7fffffff, 0xffc00001, 0x3eaaaaab, 0xbf800001, 0x80800001,
                     0x00800001, 0x7f000000, 0x01000000};
  constexpr L d[] = {0, 0x8000000000000000ull, 1, 0x8000000000000001ull, 0xfffffffffffffull,
                     0x800fffffffffffffull, 0x10000000000000ull, 0x8010000000000000ull,
                     0x3ff0000000000000ull, 0xbff0000000000000ull, 0x3fe0000000000000ull,
                     0xbfe0000000000000ull, 0x3fefffffffffffffull, 0x3ff0000000000001ull,
                     0x4000000000000000ull, 0x3ca0000000000000ull, 0xbca0000000000000ull,
                     0x3c90000000000000ull, 0x7fefffffffffffffull, 0xffefffffffffffffull,
                     0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff0000000000001ull,
                     0xfff0000000000008ull, 0x7fffffffffffffffull, 0xfff8000000000001ull,
                     0x3fd5555555555555ull, 0xbff0000000000001ull, 0x8010000000000001ull,
                     0x0010000000000001ull, 0x7fe0000000000000ull, 0x0020000000000000ull};
  const U group = i >> 16, j = i & 0xffffu;
  Inputs x{};
  for (U k = 0; k < 3; ++k) {
    x.l[k] = step(seed);
    x.d[k] = step(seed);
    if (group == 0) {
      // Cartesian product, then correlated signs and cancellation.
      const U idx = j >> (5 * k) & 31;
      x.l[k] = L(f[(idx + k + 7) & 31]) << 32 | f[idx];
      x.d[k] = d[idx];
    } else if (group == 1) {
      const U lo = choose(j, k), hi = choose(j, k + 3);
      x.l[k] = L(hi | U(x.l[k] >> 32 & 0xffff)) << 32 | (lo | U(x.l[k] & 0xffff));
      x.d[k] = (L(choose(j, k)) << 32) | (x.d[k] & 0xffffffffffffull);
    }
  }
  if (group == 0 && (j & 0x8000)) {
    x.d[2] = x.d[0] ^ 0x8000000000000000ull;
    x.l[2] = x.l[0] ^ 0x8000000080000000ull;
  } else if (group == 2) {
    // Products on either side of the smallest normal and exact cancellations.
    const U a = (j & 1 ? 0x80800000u : 0x00800000u) + ((j >> 3) & 127);
    const U b = (j & 2 ? 0xbf800000u : 0x3f800000u) + ((j >> 10) & 63) - 48;
    const U c = j & 4 ? 0u : (a ^ (b & 0x80000000u) ^ 0x80000000u);
    x.l[0] = (L(a + 0x00800000) << 32) | a;
    x.l[1] = (L(b - 0x00800000) << 32) | b;
    x.l[2] = (L(c ^ 0x80000000u) << 32) | c;
    x.d[0] = d[j & 1 ? 7 : 6] + ((j >> 3) & 127);
    x.d[1] = d[j & 2 ? 9 : 8] + ((j >> 10) & 63) - 48;
    x.d[2] = j & 4 ? 0 : x.d[0] ^ ((x.d[1] >> 63 ^ 1) << 63);
  }
  if (collide) {
    for (U k = 0; k < 3; ++k) {
      x.d[k] |= 0x7ff0000000000000ull;
      x.d[k] = (x.d[k] & ~L(7)) | (k + 1);
    }
    if (i & 3) x.d[(i & 3) - 1] = d[8];
    if (equal) {
      // Same sign and same quieted payload, possibly different signaling states.
      L value = x.d[(i & 3) == 1 ? 1 : 0];
      value &= ~(1ull << 51);
      for (U k = 0; k < 3; ++k)
        if (x.d[k] != d[8]) x.d[k] = value | (L((i >> (2 + k)) & 1) << 51);
    }
  } else {
    bool found = false;
    for (L& word : x.d) {
      if ((word & 0x7fffffffffffffffull) <= d[20]) continue;
      if (found) word = d[8];
      found = true;
    }
  }
  return x;
}

static void save(const char* type, const char* suffix, const void* p, size_t bytes) {
  char name[64];
  snprintf(name, sizeof(name), "%s%s.%s", stem, suffix, type);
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

int main(int argc, char** argv) {
  const bool colliding = argc == 2 && !strcmp(argv[1], "--collision");
  const bool equal = argc == 2 && !strcmp(argv[1], "--equal");
  if (argc != 1 && !colliding && !equal) return 1;
  const char* suffix = colliding ? "-nan" : equal ? "-same" : "";
  std::vector<Inputs> x(rows);
  std::vector<U> y(rows * stride);
  L seed = 0xdfe7092a3779b97full;
  for (U i = 0; i < rows; ++i) x[i] = sample(i, seed, colliding || equal, equal);
  const size_t ins = x.size() * sizeof(Inputs), outs = y.size() * sizeof(U);
  save("in", suffix, x.data(), ins);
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
  arithmetic<<<rows / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(y.data(), b, outs, cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(rows / 128, 128, 0, [&] { arithmetic(x.data(), y.data()); });
#endif
  save("out", suffix, y.data(), outs);
  printf("%zu output words\n", y.size());
}
