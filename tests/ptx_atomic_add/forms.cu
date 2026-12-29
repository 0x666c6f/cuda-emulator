// SPDX-License-Identifier: Apache-2.0
// Cross-check the address spaces, vector lengths, scopes, red and .noftz.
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
#include "reference.h"

using U = uint32_t;
using H = uint16_t;
constexpr U threads = 128, rows = 4096;
struct alignas(16) Word { U v[4]; };
struct Input { Word a, b; };
struct Result { Word old, value; };
struct Mode { bool block, returns, bf; U bits, lanes; bool flush; };
constexpr Mode tests[] = {
#include "types.inc"
};
constexpr U cases = sizeof(tests) / sizeof(tests[0]);
static_assert(sizeof(Word) == 16 && sizeof(Input) == 32 && sizeof(Result) == 32);

__global__ void panel(Word* mem, Result* outputs, const Input* in, const Mode* mode) {
  extern __shared__ __align__(16) Word scratch[];
  const U thread = threadIdx.x, id = blockIdx.x * threads + thread;
  const Input v = in[id];
  const U sm_addr = U(__cvta_generic_to_shared(scratch + thread));
  for (U j = 0; j < cases; ++j) {
    Word* ptr = mode[j].block ? scratch + thread : mem + id;
    *ptr = v.a;
    Result out = {{{0x75757575u,0x76767676u,0x77777777u,0x78787878u}}, {}};
    switch (j) {
#include "cases.inc"
    }
    out.value = *ptr;
    outputs[j * rows + id] = out;
  }
}

static U random_word(U& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 17;
  seed ^= seed << 5;
  return seed;
}

static Input make_input(U i, U& state) {
  const U edge[] = {0, 0x80000000u, 1, 0x80000001u, 0x7fffffu, 0x807fffffu, 0x800000u, 0x80800000u,
                    0x800001u, 0x80800001u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7f800001u,
                    0xff800001u, 0x7fc00000u, 0xffc00000u, 0x7fffffffu, 0xffffffffu, 0x3f800000u, 0xbf800000u,
                    0x33800000u, 0xb3800000u, 0x337fffffu, 0x33800001u, 0x40000000u, 0xc0000000u,
                    0x0080ffffu, 0x807ff800u, 0x7f812345u, 0xffc0dcccu};
  const H codes[] = {0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x007f, 0x807f, 0x0080, 0x8080,
                     0x3c00, 0xbc00, 0x3f80, 0xbf80, 0x7c00, 0xfc00, 0x7bff, 0xfbff, 0x7c01, 0xfc01, 0x7eff,
                     0xfeff, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7f81, 0xff81, 0x7fff, 0xffff};
  Input v{};
  for (U k = 0; k < 4; ++k) {
    U x = i + k * 19, y = (i >> 5) + k * 5;
    U a = random_word(state), b = random_word(state);
    if (i < 1024) {
      a = edge[x & 31];
      b = edge[y & 31];
    } else if (i < 2048) {
      a = codes[x & 31] | (U(codes[(x + 7) & 31]) << 16);
      b = codes[y & 31] | (U(codes[(y + 23) & 31]) << 16);
    } else if (i < 3072) {
      a = (a & 0x800fffffu) | (i & 1 ? 0x00800000u : 0x00700000u);
      b = ((a ^ 0x80000000u) & 0xffffffc0u) + (b & 63u);
    }
    v.a.v[k] = a;
    v.b.v[k] = b;
  }
  return v;
}

static Result expect(const Mode& m, const Input& v) {
  Result out = {{{0x75757575u,0x76767676u,0x77777777u,0x78787878u}}, v.a};
  if (m.returns) memcpy(&out.old, &v.a, m.lanes * (m.bits / 8));
  for (U k = 0; k < m.lanes; ++k) {
    if (m.bits == 16) {
      const U shift = (k & 1) * 16;
      const H a = H(v.a.v[k/2] >> shift), b = H(v.b.v[k/2] >> shift);
      const U x = m.bf ? reference::add<7,8>(a,b) : reference::add<10,5>(a,b);
      U& dst = out.value.v[k/2];
      dst = (dst & ~(65535u << shift)) | (x << shift);
    } else {
      const U a = v.a.v[k], b = v.b.v[k];
      out.value.v[k] = m.flush && !m.block ? reference::add<23,8,true>(a,b) : reference::add<23,8>(a,b);
    }
  }
  return out;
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
alignas(16) thread_local Word scratch[threads + 256];
#endif

int main() {
  std::vector<Input> input(rows);
  std::vector<Result> result(rows * cases);
  U seed = 0x77dd55d5u;
  for (U i = 0; i < rows; ++i) input[i] = make_input(i, seed);
  store("forms.in", input);
  constexpr size_t sm = threads * sizeof(Word);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  Word* m;
  Result* y;
  Input* x;
  Mode* t;
  check(cudaMalloc(&m, rows * sizeof(Word)));
  check(cudaMalloc(&x, rows * sizeof(Input)));
  check(cudaMalloc(&y, result.size() * sizeof(Result)));
  check(cudaMalloc(&t, sizeof(tests)));
  check(cudaMemcpy(x, input.data(), rows * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemcpy(t, tests, sizeof(tests), cudaMemcpyHostToDevice));
  panel<<<rows / threads, threads, sm>>>(m, y, x, t);
  check(cudaGetLastError());
  check(cudaMemcpy(result.data(), y, result.size() * sizeof(Result), cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
  check(cudaFree(t));
  check(cudaFree(m));
#else
  std::vector<Word> m(rows);
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(rows / threads, threads, sm, [&] { panel(m.data(), result.data(), input.data(), tests); });
#endif
  store("forms.out", result);
  unsigned bad = 0;
  for (U j = 0; j < cases; ++j) {
    unsigned differences = 0;
    for (U i = 0; i < rows; ++i) {
      const Result ref = expect(tests[j], input[i]);
      const Result& got = result[j * rows + i];
      if (memcmp(&got,&ref,sizeof(ref))) {
        if (!differences++)
          printf("case %u row %u a %08x b %08x expected %08x got %08x\n",j,i,input[i].a.v[0],input[i].b.v[0],
                 ref.value.v[0],got.value.v[0]);
      }
    }
    bad += differences;
  }
  printf("%u opcodes, %u rows, %u wrong records\n", cases, rows, bad);
  return bad != 0;
}
