// SPDX-License-Identifier: Apache-2.0
// Local names in a PTX block start with a doubled percent in inline asm.
// Exercise both a stem shared with a special register and a fresh name.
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

namespace {
using U = uint32_t;
using L = unsigned long long;
constexpr unsigned rows = 65536, block = 64, cols = 16;

__global__ void names(const L* in, L* out) {
  for (U i = blockDim.x * blockIdx.x + threadIdx.x; i < rows; i += gridDim.x * blockDim.x) {
    L* dst = out + cols * i;
#ifdef COLLIDE
#define SUFFIX ""
#else
#define SUFFIX "_local"
#endif
#define PAIR(slot, reg) do { \
  L v = in[cols * i + (slot)], w = in[cols * i + (slot) + 1]; \
  asm volatile("{ .reg .u64 %%" reg SUFFIX ", %%value; .reg .pred %%take; " \
               "mov.u64 %%" reg SUFFIX ", %0; mov.u64 %%value, %1; " \
               "setp.lt.u64 %%take, %%" reg SUFFIX ", %%value; " \
               "selp.u64 %0, %%value, %%" reg SUFFIX ", %%take; " \
               "selp.u64 %1, %%" reg SUFFIX ", %%value, %%take; }" : "+l"(v), "+l"(w)); \
  dst[slot] = v; dst[(slot) + 1] = w; \
} while (false)
    PAIR(0, "clock64");
    PAIR(2, "globaltimer");
    PAIR(4, "gridid");
    PAIR(6, "pm0_64");
    PAIR(8, "pm7_64");
    PAIR(10, "current_graph_exec");
    PAIR(12, "is_explicit_cluster");
    PAIR(14, "value2");
#undef PAIR
#undef SUFFIX
  }
}

void write_file(const char* name, const std::vector<L>& words) {
  FILE* f = std::fopen(name, "wb");
  if (!f || std::fwrite(words.data(), sizeof(L), words.size(), f) != words.size() || std::fclose(f)) std::exit(5);
}
#ifdef __CUDACC__
void check(cudaError_t v) {
  if (v != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(3);
  }
}
#endif
}  // namespace

int main() {
  std::vector<L> src(rows * cols), dst(rows * cols, 0x9292929292929292ull);
  for (U row = 0; row < rows; ++row) {
    for (U k = 0; k < cols; ++k)
      src[cols * row + k] = (L(row) * 0x0001000100010001ull) ^ (L(k * k + 1) * 0xf3a5309e668f980dull);
    if ((row & 15u) == 7) src[cols * row + 5] = src[cols * row + 4];
  }
  write_file("locals.in", src);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  L *a, *b;
  const size_t n = src.size() * sizeof(L);
  check(cudaMalloc(&a, n));
  check(cudaMalloc(&b, n));
  check(cudaMemcpy(a, src.data(), n, cudaMemcpyHostToDevice));
  check(cudaMemset(b, 0x35, n));
  names<<<rows / block, block>>>(a, b);
  check(cudaGetLastError());
  check(cudaMemcpy(dst.data(), b, n, cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  alignas(128) static thread_local U shared[4096];
  emu::shared_region(shared, sizeof(shared));
  emu::run_grid(dim3(1), dim3(block), 0, [&] { names(src.data(), dst.data()); });
#endif
  write_file("locals.out", dst);
}
