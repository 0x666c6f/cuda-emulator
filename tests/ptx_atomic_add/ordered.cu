// SPDX-License-Identifier: Apache-2.0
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

using U = uint32_t;
using H = uint16_t;
constexpr U threads = 128, rows = 131072, cases = 14;
struct alignas(16) Word { U v[4]; };
struct Input { Word a, b; };
struct Result { Word old, value; };
static_assert(sizeof(Word) == 16 && sizeof(Input) == 32 && sizeof(Result) == 32);

__global__ void panel(Word* mem, Result* out, const Input* in) {
  extern __shared__ __align__(16) Word tmp[];
  const U thread = threadIdx.x, id = blockIdx.x * threads + thread;
  Input item = in[id];
  const Word b = item.b;
  for (U j = 0; j < cases; ++j) {
    Word* p = j < 10 ? mem + id : tmp + thread;
    *p = item.a;
    Word old = {{0x75757575u, 0x76767676u, 0x77777777u, 0x78787878u}};
#ifdef NATIVE
#define CALL(T, NAME) do {                                           \
      T x;                                                          \
      memcpy(&x, &b, sizeof(T));                                    \
      T r = NAME(reinterpret_cast<T*>(p), x);                       \
      memcpy(&old, &r, sizeof(T));                                  \
    } while (0)
    switch (j) {
      case 0: CALL(float2, atomicAdd); break;
      case 1: CALL(float2, atomicAdd_block); break;
      case 2: CALL(float2, atomicAdd_system); break;
      case 3: CALL(float4, atomicAdd); break;
      case 4: CALL(float4, atomicAdd_block); break;
      case 5: CALL(float4, atomicAdd_system); break;
      case 6: case 10: CALL(__half, atomicAdd); break;
      case 7: case 11: CALL(__half2, atomicAdd); break;
      case 8: case 12: CALL(__nv_bfloat16, atomicAdd); break;
      case 9: case 13: CALL(__nv_bfloat162, atomicAdd); break;
    }
#undef CALL
#else
#define V2(scope) asm volatile("atom.global" scope ".add.v2.f32 {%0,%1},[%2],{%3,%4};" \
                            : "=r"(old.v[0]), "=r"(old.v[1]) : "l"(p), "r"(b.v[0]), "r"(b.v[1]) : "memory")
#define V4(scope) asm volatile("atom.global" scope ".add.v4.f32 {%0,%1,%2,%3},[%4],{%5,%6,%7,%8};" \
                            : "=r"(old.v[0]), "=r"(old.v[1]), "=r"(old.v[2]), "=r"(old.v[3]) \
                            : "l"(p), "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]) : "memory")
#define ONE(type) do {                                                                       \
      H r;                                                                                   \
      asm volatile("{ atom.add.noftz." type " %0,[%1],%2; }" : "=h"(r) : "l"(p), "h"(H(b.v[0])) : "memory"); \
      old.v[0] = (old.v[0] & 0xffff0000u) | r;                                              \
    } while (0)
#define TWO(type) asm volatile("{ atom.add.noftz." type " %0,[%1],%2; }"                     \
                            : "=r"(old.v[0]) : "l"(p), "r"(b.v[0]) : "memory")
    switch (j) {
      case 0: V2(""); break;
      case 1: V2(".cta"); break;
      case 2: V2(".sys"); break;
      case 3: V4(""); break;
      case 4: V4(".cta"); break;
      case 5: V4(".sys"); break;
      case 6: case 10: ONE("f16"); break;
      case 7: case 11: TWO("f16x2"); break;
      case 8: case 12: ONE("bf16"); break;
      case 9: case 13: TWO("bf16x2"); break;
    }
#undef V2
#undef V4
#undef ONE
#undef TWO
#endif
    out[id * cases + j] = {old, *p};
  }
}

static U step(U& x) {
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x;
}

static Input make_input(U i, U& state, bool holdout) {
  const U edge[] = {0, 0x80000000u, 1, 0x80000001u, 0x7fffffu, 0x807fffffu, 0x800000u, 0x80800000u,
                    0x800001u, 0x80800001u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7f800001u,
                    0xff800001u, 0x7fc00000u, 0xffc00000u, 0x7fffffffu, 0xffffffffu, 0x3f800000u, 0xbf800000u,
                    0x33800000u, 0xb3800000u, 0x337fffffu, 0x33800001u, 0x40000000u, 0xc0000000u,
                    0x0080ffffu, 0x807ff800u, 0x7f812345u, 0xffc0dcccu};
  Input v{};
  for (U j = 0; j < 4; ++j) {
    U a = step(state), b = step(state);
    if (i < 65536) {
      const U t = i + 137u * j;
      a = U(H(t)) | (U(H(t * 173 + 1141)) << 16);
      b = U(H((holdout ? 0x85d5u : 0x7c01u) * t + 3u)) | (U(H(0x33adu * t + 7)) << 16);
    } else if (i < 66560) {
      a = edge[(i + 19 * j) & 31];
      b = edge[((i >> 5) + 7 * j) & 31];
    } else if (i < 82944) {
      a = (a & 0x800fffffu) | (i & 1 ? 0x00800000u : 0x00700000u);
      b = ((a ^ 0x80000000u) & 0xffffffc0u) + (b & 63u);
    } else if (i < 99328) {
      b = a ^ 0x80008000u;
    } else if (i < 107520) {
      a |= 0x7f800000u;
      b |= 0x7f800000u;
    }
    v.a.v[j] = a;
    v.b.v[j] = b;
  }
  return v;
}

template <class T> static void store(const char* name, const std::vector<T>& values) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(values.data(), sizeof(T), values.size(), f) != values.size() || fclose(f)) std::exit(2);
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#else
alignas(16) thread_local Word tmp[threads + 256];
#endif

int main(int argc, char**) {
  std::vector<Input> input(rows);
  std::vector<Result> result(rows * cases);
  U seed = argc == 1 ? 0x123fed87u : 0x93de895bu;
  for (U i = 0; i < rows; ++i) input[i] = make_input(i, seed, argc != 1);
  store("ordered.in", input);
  constexpr size_t sm = threads * sizeof(Word);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  Word* m;
  Result* y;
  Input* x;
  check(cudaMalloc(&m, rows * sizeof(Word)));
  check(cudaMalloc(&x, rows * sizeof(Input)));
  check(cudaMalloc(&y, result.size() * sizeof(Result)));
  check(cudaMemcpy(x, input.data(), rows * sizeof(Input), cudaMemcpyHostToDevice));
  panel<<<rows / threads, threads, sm>>>(m, y, x);
  check(cudaGetLastError());
  check(cudaMemcpy(result.data(), y, result.size() * sizeof(Result), cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
  check(cudaFree(m));
#else
  std::vector<Word> m(rows);
  emu::shared_region(tmp, sizeof(tmp));
  emu::run_grid(rows / threads, threads, sm, [&] { panel(m.data(), result.data(), input.data()); });
#endif
  store("ordered.out", result);
}
