// SPDX-License-Identifier: Apache-2.0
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
constexpr U width = 128, groups = 256;
struct Record { U specific, copy[4], after[4], old[4]; };
static_assert(sizeof(Record) == 52);

__global__ void sweep(Record* out, const U* in) {
  extern __shared__ __align__(128) U storage[];
  const U thread = threadIdx.x, id = blockIdx.x * width + thread;
  U* p = storage + thread * 4;
  L relative;
  asm volatile("cvta.to.shared.u64 %0,%1;" : "=l"(relative) : "l"(p));
  const U d = U(relative);
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(d), "l"(in + id * 4) : "memory");
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  Record& r = out[id];
  r.specific = d;
  for (U j = 0; j < 4; ++j) r.copy[j] = p[j];
#ifdef UPDATE128
  using Q = unsigned __int128;
  Q old, value;
  const L lo = (L(id) << 32) | (id ^ 0xaa551283u);
  const L hi = (L(id + 1) << 32) | (id ^ 0xff33d6b8u);
  asm volatile("mov.b128 %0,{%1,%2};" : "=q"(value) : "l"(lo), "l"(hi));
  asm volatile("atom.shared.cta.exch.b128 %0,[%1],%2;" : "=q"(old) : "r"(d), "q"(value) : "memory");
  for (U j = 0; j < 4; ++j) {
    r.old[j] = U(old >> (32 * j));
    r.after[j] = p[j];
  }
#else
  for (U j = 0; j < 4; ++j) {
    r.old[j] = 0;
    r.after[j] = 0;
  }
#endif
}
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#else
alignas(128) thread_local U storage[width * 4 + 1024];
#endif

int main() {
  std::vector<U> in(groups * width * 4);
  std::vector<Record> out(groups * width);
  U seed = 0x74c382af;
  for (U& word : in) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    word = seed;
  }
  constexpr size_t bytes = width * 4 * sizeof(U);
  const size_t a = in.size() * sizeof(U), b = out.size() * sizeof(Record);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  U* src;
  Record* dst;
  check(cudaMalloc(&src, a));
  check(cudaMalloc(&dst, b));
  check(cudaMemcpy(src, in.data(), a, cudaMemcpyHostToDevice));
  sweep<<<groups, width, bytes>>>(dst, src);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), dst, b, cudaMemcpyDeviceToHost));
  check(cudaFree(src));
  check(cudaFree(dst));
#else
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(groups, width, bytes, [&] { sweep(out.data(), in.data()); });
#endif
  FILE* f = fopen("pipeline.in", "wb");
  FILE* g = fopen("pipeline.out", "wb");
  if (!(f && g)) return 3;
  if (fwrite(in.data(), 1, a, f) != a || fwrite(out.data(), 1, b, g) != b) return 3;
  return fclose(f) || fclose(g);
}
