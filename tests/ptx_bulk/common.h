// SPDX-License-Identifier: Apache-2.0
// What the sources here share: shared memory of the launch, drawn numbers and launches, for a GB10 with nvcc and for the emulator.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#if defined(__CUDACC__) && !defined(CUDA_EMU_NVCC)
#include <cuda.h>
#include <cuda_runtime.h>
#define SHARED extern __shared__ __align__(128) unsigned char smem[];
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "cuda.h"
#include "ptx_traps.h"
#define SHARED unsigned char* const smem = emu::B.sm;
#endif

typedef uint32_t U;
typedef uint64_t L;
typedef unsigned char Byte;
__device__ inline U at(const void* p) { return (U)__cvta_generic_to_shared(p); }

struct Random {
  L s;
  __host__ __device__ L next() {
    L z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  __host__ __device__ U below(U n) { return U((next() >> 32) * n >> 32); }
};

/* ---- launches. 0 clusters: one without a cluster dimension ---- */

#if defined(__CUDACC__) && !defined(CUDA_EMU_NVCC)
void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(1);
}
template <class T>
struct Gpu {
  T* p;
  size_t n;
  explicit Gpu(size_t n_) : n(n_) { ok(cudaMalloc(&p, n * sizeof(T))), ok(cudaMemset(p, 0xC3, n * sizeof(T))); }
  explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) { ok(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> back() { std::vector<T> v(n); ok(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
template <class... P, class... A>
void launch(dim3 blocks, U threads, U clusters, size_t bytes, void (*kernel)(P...), A... args) {
  cudaLaunchConfig_t c = {};
  cudaLaunchAttribute a = {};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = clusters, a.val.clusterDim.y = a.val.clusterDim.z = 1;
  c.gridDim = blocks, c.blockDim = threads, c.dynamicSmemBytes = bytes, c.attrs = &a, c.numAttrs = clusters > 0;
  ok(cudaLaunchKernelEx(&c, kernel, P(args)...)), ok(cudaDeviceSynchronize());
}
#else
template <class T>
struct Gpu {
  std::vector<T> v;
  T* p;
  size_t n;
  static T* aligned(std::vector<T>& v, size_t n) { v.resize(n + 128 / sizeof(T) + 1); uintptr_t a = (uintptr_t)v.data(); return (T*)((a + 127) / 128 * 128); }
  explicit Gpu(size_t n_) : p(aligned(v, n_)), n(n_) { memset((void*)p, 0xC3, n * sizeof(T)); }
  explicit Gpu(const std::vector<T>& from) : Gpu(from.size()) { memcpy((void*)p, from.data(), n * sizeof(T)); }
  std::vector<T> back() { return std::vector<T>(p, p + n); }
};
template <class... P, class... A>
void launch(dim3 blocks, U threads, U clusters, size_t bytes, void (*kernel)(P...), A... args) {
  const auto ready = [] {
    alignas(128) static thread_local unsigned char region[1 << 14];
    emu::shared_region(region, sizeof region);
  };
  ready();
  emu::blocks_together(clusters > 1 ? 2 * clusters : 1, ready, 1u << 18);
  emu::run_grid(blocks, dim3(threads), clusters ? dim3(clusters) : dim3(0, 0, 0), bytes, [&] { kernel(P(args)...); });
}
#endif

template <class T>
void save(FILE* f, const std::vector<T>& v) {
  if (fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) exit(5);
}
