// SPDX-License-Identifier: Apache-2.0
// Compile the same 82 scalar, packed and three-source cases on GB10 and the emulator.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

using H = uint16_t;
using U = uint32_t;
using L = uint64_t;
struct Inputs {
  U f[3], h[2], b[2], pad;
  L d[2];
};
struct Out { U v[84]; };
constexpr U rows = 8 * 65536;
static_assert(sizeof(Inputs) == 48 && sizeof(Out) == 336);

template <class To, class From>
__device__ To raw(From x) {
  static_assert(sizeof(To) == sizeof(x));
  To v;
  memcpy(&v, &x, sizeof(v));
  return v;
}

__device__ U word(H v) { return v; }
__device__ U word(U v) { return v; }
__device__ U word(float v) { return raw<U>(v); }

__global__ void extrema(const Inputs* input, Out* out) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  const Inputs x = input[i];
  U* p = out[i].v;
  const float a = raw<float>(x.f[0]), b = raw<float>(x.f[1]), c = raw<float>(x.f[2]);
  const double da = raw<double>(x.d[0]), db = raw<double>(x.d[1]);
  // Columns follow the two, three and double order below. Use raw integer
  // registers for the packed instructions and no casts on FP32 or FP64.
#define TWO(OP, TYPE, REG, A, B) do { \
    TYPE v; \
    asm volatile(OP " %0,%1,%2;" : "=" REG(v) : REG(A), REG(B)); \
    *p++ = word(v); \
  } while (false)
#define PAIRS(OP, SUFFIX, TYPE, REG, A, B) \
  TWO(OP SUFFIX, TYPE, REG, A, B); \
  TWO(OP ".NaN" SUFFIX, TYPE, REG, A, B); \
  TWO(OP ".xorsign.abs" SUFFIX, TYPE, REG, A, B); \
  TWO(OP ".NaN.xorsign.abs" SUFFIX, TYPE, REG, A, B)
#define BOTH(P, SUFFIX, TYPE, REG, A, B) \
  PAIRS("min" P, SUFFIX, TYPE, REG, A, B); \
  PAIRS("max" P, SUFFIX, TYPE, REG, A, B)
  BOTH("", ".f16", H, "h", H(x.h[0]), H(x.h[1]));
  BOTH(".ftz", ".f16", H, "h", H(x.h[0]), H(x.h[1]));
  BOTH("", ".f16x2", U, "r", x.h[0], x.h[1]);
  BOTH(".ftz", ".f16x2", U, "r", x.h[0], x.h[1]);
  BOTH("", ".bf16", H, "h", H(x.b[0]), H(x.b[1]));
  BOTH("", ".bf16x2", U, "r", x.b[0], x.b[1]);
  BOTH("", ".f32", float, "f", a, b);
  BOTH(".ftz", ".f32", float, "f", a, b);
#undef BOTH
#undef PAIRS
#undef TWO
#define THREE(OP) do { \
    float v; \
    asm volatile(OP ".f32 %0,%1,%2,%3;" : "=f"(v) : "f"(a), "f"(b), "f"(c)); \
    *p++ = raw<U>(v); \
  } while (false)
#define THREE_SET(OP) THREE(OP); THREE(OP ".NaN"); THREE(OP ".abs"); THREE(OP ".NaN.abs")
  THREE_SET("min");
  THREE_SET("max");
  THREE_SET("min.ftz");
  THREE_SET("max.ftz");
#undef THREE_SET
#undef THREE
  double lo, hi;
  asm volatile("min.f64 %0,%1,%2;" : "=d"(lo) : "d"(da), "d"(db));
  asm volatile("max.f64 %0,%1,%2;" : "=d"(hi) : "d"(da), "d"(db));
  memcpy(p, &lo, 8);
  memcpy(p + 2, &hi, 8);
}

// Explicit cross-products of boundaries, then sweeps of the entire high
// word and seeded non-symmetric partners. No floating operations set inputs.
static L next_bits(L& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return seed;
}

static L mix(L x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

static void generate(std::vector<Inputs>& inputs, bool collision) {
  constexpr U f[32] = {
    0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
    0x3f800000, 0xbf800000, 0x40000000, 0xc0000000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
    0x7f800001, 0xff800001, 0x7fbfffff, 0xffbfffff, 0x7fc00000, 0xffc00000, 0x7fffffff, 0xffffffff,
    0x7f910012, 0xffbb1234, 0x7feff123, 0xffdc5678, 2, 0x80000002, 0x3f7fffff, 0xbf7fffff,
  };
  constexpr L d[24] = {
    0, 0x8000000000000000ull, 1, 0x8000000000000001ull, 0xfffffffffffffull, 0x800fffffffffffffull,
    0x10000000000000ull, 0x8010000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull,
    0x7fefffffffffffffull, 0xffefffffffffffffull, 0x7ff0000000000000ull, 0xfff0000000000000ull,
    0x7ff0000000000001ull, 0xfff0000000000001ull, 0x7ff7ffffffffffffull, 0xfff7ffffffffffffull,
    0x7ff8000000000000ull, 0xfff8000000000000ull, 0x7ff982969775ffffull, 0xfff93eae14289fffull,
    0x7fffffffffffffffull, 0xffffffffffffffffull,
  };
  L seed = 0x837ff439951d759aull;
  for (U i = 0; i < rows; ++i) {
    Inputs& x = inputs[i];
    const U j = i & 0xffffu, k = i >> 16;
    for (U n = 0; n < 3; ++n) {
      const U z = U(next_bits(seed));
      if (i < 32768) x.f[n] = f[(i >> (n * 5)) & 31];
      else if (k == 1) x.f[n] = n == 0 ? j << 16 : 0;
      else if (k == 2) x.f[n] = n == 1 ? (j << 16) | 0x0001u : 0xff800001u;
      else if (k == 3) x.f[n] = n == 2 ? (j << 16) | 0xffffu : f[(j + n * 11) & 31];
      else if (k == 4) x.f[n] = n == 1 ? z : (z | 0x7f800000u);
      else x.f[n] = z;
    }
    for (U n = 0; n < 2; ++n) {
      const L z = next_bits(seed);
      if (i < 24 * 24) x.d[n] = d[n == 0 ? i % 24 : i / 24];
      else if (k == 1) x.d[n] = n == 0 ? L(j) << 48 : d[j % 24];
      else if (k == 2) x.d[n] = n == 0 ? z : (L(j) << 48) | 0x0000ffffffffffffull;
      else x.d[n] = z;
    }
    // Disagreeing NaN payloads do not have a context-independent answer.
    // Probe them separately, in exactly the same order as holdout.cu.
    constexpr L q = 1ull << 51, inf = 0x7ff0000000000000ull, mag = 0x7fffffffffffffffull;
    if (collision) {
      for (U n = 0; n < 2; ++n) {
        const U flags = i >> (n * 2);
        x.d[n] = (mix(2ull*i + 17 + n) & (q - 1)) | (L(flags & 1) << 63) | (L((flags >> 1) & 1) << 51) | inf | 1;
      }
    } else {
      if (k == 3) x.d[0] |= inf | 1;
      if (k == 4) x.d[1] |= inf | 1;
      if (k == 5) x.d[0] = x.d[1] | inf | 1;
      if (k == 5 || ((x.d[0] & mag) > inf && (x.d[1] & mag) > inf)) x.d[1] = x.d[0] ^ q;
    }
    for (int bf = 0; bf < 2; ++bf) {
      const U inf = bf ? 0x7f80 : 0x7c00;
      const U stride = bf ? 0x1445 : 0x2247;
      const U v = j | ((j * stride + 5231) << 16);
      const U w = (j * 65533u + 2873u) & 65535u;
      const U snan = inf | 1, qnan = inf | (bf ? 0x40 : 0x200);
      const U fixed[] = {0, 0x80008000u, 0x00018001u, snan | ((qnan | 0x8000u) << 16),
                         qnan | ((snan | 0x8000u) << 16), v ^ 0x80008000u,
                         w | ((j * 31877u) << 16), U(next_bits(seed))};
      U* pair = bf ? x.b : x.h;
      pair[k & 1] = v;
      pair[(k & 1) ^ 1] = fixed[k];
    }
    x.pad = 0;
  }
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

int main(int argc, char** argv) {
  const bool collision = argc == 2 && !strcmp(argv[1], "--collision");
  if (argc != 1 && !collision) return 1;
  std::vector<Inputs> x(rows);
  std::vector<Out> y(rows);
  generate(x, collision);
  save(collision ? "collision.in" : "extrema.in", x);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Inputs* a;
  Out* b;
  check(cudaMalloc(&a, sizeof(Inputs) * rows));
  check(cudaMalloc(&b, sizeof(Out) * rows));
  check(cudaMemcpy(a, x.data(), sizeof(Inputs) * rows, cudaMemcpyHostToDevice));
  extrema<<<rows / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(y.data(), b, sizeof(Out) * rows, cudaMemcpyDeviceToHost));
  check(cudaFree(a));
  check(cudaFree(b));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(rows / 128, 128, 0, [&] { extrema(x.data(), y.data()); });
#endif
  save(collision ? "collision.out" : "extrema.out", y);
}
