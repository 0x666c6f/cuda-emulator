// SPDX-License-Identifier: Apache-2.0
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

using U = uint32_t;
using L = unsigned long long;
struct alignas(32) Argument { U words[32]; };
struct alignas(16) Word { U words[4]; };
struct Record { U word[16]; };
constexpr unsigned rows = 1024;
#ifdef __CUDACC__
__constant__ Word symbols[32];
#else
Word symbols[32];
alignas(128) thread_local Word region[1024];
struct Abi { Record* y; const U* x; U count; Argument param; };
#endif

template<int N> __global__ void sweep(Record* y, const U* x, U count,
#ifdef __CUDACC__
                                      const __grid_constant__ Argument arg
#else
                                      const Argument& arg
#endif
                                      ) {
  Word local[N];
#ifdef __CUDACC__
  extern __shared__ __align__(128) Word dynamic[];
  __shared__ Word stat[N];
#else
  // The host harness provides a single shared region with an aligned suffix.
  Word* stat = region;
  Word* dynamic = stat + ((N + 7) & ~7);
  using emu::ptx::Region;
  using emu::ptx::Space;
  Region arg_binding(Space::parameter, &arg, sizeof(arg), offsetof(Abi, param));
  Region constants(Space::constant, symbols, sizeof(symbols));
  Region frame(Space::local, local, sizeof(local), 0xfffdc0 - sizeof(local));
#endif
  const U thread = threadIdx.x, id = blockIdx.x * blockDim.x + thread;
  for (U j = thread; j < N; j += blockDim.x) stat[j].words[1] = x[j] ^ blockIdx.x;
  dynamic[thread].words[2] = x[id] ^ U(N);
  const U si = (41 * id + 3) % N, li = (13 * id + 7) % N;
  const U di = (17 * thread + 1) % count;
  const U ci = (3 * id + 7) % 32, pi = (11 * id + 5) % 32;
  local[li].words[3] = x[id] + li;
  __syncthreads();
  Record out{};
  L a, b;
#define TRANSFER(field, space, object) do {                                                      \
    const U* ptr = (object);                                                                     \
    asm volatile("cvta.to." space ".u64 %0,%1;" : "=l"(a) : "l"(ptr));                           \
    asm volatile("cvta." space ".u64 %0,%1;" : "=l"(b) : "l"(a));                               \
    out.word[field] = U(a);                                                                      \
    out.word[field + 5] = *reinterpret_cast<const U*>(b);                                         \
    out.word[field + 10] = b == reinterpret_cast<L>(ptr) && (a >> 32) == 0;                       \
  } while (0)
  TRANSFER(0, "shared", &stat[si].words[1]);
  TRANSFER(1, "shared::cta", &dynamic[di].words[2]);
  TRANSFER(2, "local", &local[li].words[3]);
  TRANSFER(3, "const", &symbols[ci].words[0]);
  TRANSFER(4, "param::entry", &arg.words[pi]);
#undef TRANSFER
  const U* p = &arg.words[pi];
  asm volatile("cvta.to.global.u64 %0,%1;" : "=l"(a) : "l"(p));
  asm volatile("cvta.global.u64 %0,%1;" : "=l"(b) : "l"(a));
  out.word[15] = a == b && a == reinterpret_cast<L>(p);
  y[id] = out;
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#endif

template<int N> void run(Record* y, const U* x, Argument arg, FILE* f) {
  std::vector<Record> answers(rows);
  for (unsigned threads : {32u, 64u, 128u}) {
#ifdef __CUDACC__
    sweep<N><<<rows / threads, threads, threads * sizeof(Word)>>>(y, x, threads, arg);
    check(cudaGetLastError());
    check(cudaMemcpy(answers.data(), y, rows * sizeof(Record), cudaMemcpyDeviceToHost));
#else
    const size_t bytes = ((N + 7) / 8 * 8 + threads) * sizeof(Word);
    emu::shared_region(region, sizeof(region));
    emu::run_grid(rows / threads, threads, bytes, [&] { sweep<N>(answers.data(), x, threads, arg); });
    (void)y;
#endif
    if (fwrite(answers.data(), sizeof(Record), rows, f) != rows) std::exit(3);
  }
}

int main(int argc, char**) {
  std::vector<U> words(rows + 4 * 32 + 32);
  U seed = argc == 1 ? 0x7f4613ca : 0xbebbd33f;
  for (U& v : words) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    v = seed;
  }
  FILE* in = fopen("layout.in", "wb");
  if (!in || fwrite(words.data(), sizeof(U), words.size(), in) != words.size() || fclose(in)) return 3;
  FILE* f = fopen("layout.out", "wb");
  if (!f) return 3;
  Argument arg;
  memcpy(&arg, words.data() + rows + 128, sizeof(arg));
  Record* y = nullptr;
  U* x = nullptr;
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  check(cudaMalloc(&y, rows * sizeof(Record)));
  check(cudaMalloc(&x, rows * sizeof(U)));
  check(cudaMemcpy(x, words.data(), rows * sizeof(U), cudaMemcpyHostToDevice));
  check(cudaMemcpyToSymbol(symbols, words.data() + rows, 128 * sizeof(U)));
#else
  memcpy(symbols, words.data() + rows, 128 * sizeof(U));
  x = words.data();
#endif
  run<2>(y, x, arg, f);
  run<5>(y, x, arg, f);
  run<6>(y, x, arg, f);
  run<10>(y, x, arg, f);
  run<15>(y, x, arg, f);
  run<17>(y, x, arg, f);
  run<23>(y, x, arg, f);
  run<25>(y, x, arg, f);
  run<31>(y, x, arg, f);
  run<33>(y, x, arg, f);
  run<63>(y, x, arg, f);
  run<65>(y, x, arg, f);
  run<129>(y, x, arg, f);
  run<255>(y, x, arg, f);
#ifdef __CUDACC__
  check(cudaFree(x));
  check(cudaFree(y));
#endif
  return fclose(f);
}
