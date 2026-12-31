// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "words.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ATOMICS
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

namespace {
template <class T>
__device__ static T get(const void* origin) {
  T value;
  memcpy(&value, origin, sizeof(T));
  return value;
}
template <class T>
__device__ static T first(const U128& v) { return get<T>(&v); }
template <class T>
__device__ static void put(void* target, T value) { memcpy(target, &value, sizeof(T)); }

// Return the size of the interval the instruction may update. The caller
// checks all 48 bytes outside that interval modulo the length of the write.
__device__ static U execute(U op, U128* where, const Example& source, unsigned char* result) {
  switch (op) {
#include "run.inc"
    default: return 17;
  }
}

__global__ void collect(const Trial* args, U128* global, unsigned char* answers, U* bad, bool all) {
#ifdef __CUDACC__
  extern __shared__ __align__(16) U128 shared[];
#else
  auto* shared = reinterpret_cast<U128*>(emu::B.sm);
#endif
  const U i = blockIdx.x * threads + threadIdx.x;
  U faults = 0;
  for (U kind = 0; kind < 2; ++kind) {
    U128* p = (kind ? shared + 3 * threadIdx.x : global + 3 * i) + 1;
    unsigned char* out = answers + (2 * i + kind) * stride;
    const Trial trial = args[i];
    Example stable = trial.fp;
    const L x = L(stable.before), y = L(stable.operand);
    constexpr L mag = 0x7fffffffffffffffull, quiet = 1ull << 51;
    if (!all && kind && (x & mag) > 0x7ff0000000000000ull && (y & mag) > 0x7ff0000000000000ull &&
        (x | quiet) != (y | quiet)) stable.operand = 0x3ff0000000000000ull;
    for (U op = 0; op != operations; ++op) {
      U n = op % 41;
      const Example& e = n == 23 ? stable : (n == 4 || n == 8 || n == 22) ? trial.fp : trial.word;
      const U128 lo = ~e.before ^ op, hi = e.operand ^ (U128(op) << 80);
      p[-1] = lo;
      p[0] = e.before;
      p[1] = hi;
      const U width = execute(op, p, e, out);
      const U128 unchanged = width < 16 ? (~U128(0) << (width * 8)) : 0;
      if (width > 16 || p[-1] != lo || p[1] != hi || ((p[0] ^ e.before) & unchanged)) ++faults;
    }
  }
  bad[i] = faults;
}

template <class T>
void save(const char* name, const std::vector<T>& data) {
  FILE* f = std::fopen(name, "wb");
  if (!f || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(5);
}
#ifdef __CUDACC__
void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(3);
}
#endif
}  // namespace

int main(int argc, char** argv) {
  const bool all = argc == 2 && !std::strcmp(argv[1], "all");
  if (argc != 1 && !all) return 7;
  std::vector<Trial> samples(rows);
  for (U i = 0; i != rows; ++i) samples[i] = make_input(i);
  std::vector<unsigned char> data(2 * rows * stride);
  std::vector<U> faults(rows, ~0u);
  constexpr U shared = threads * 48;
  save("relaxed.in", samples);
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  if (property.major != 12 || property.minor != 1 || !std::strstr(property.name, "GB10")) return 2;
  Trial* source;
  U128* cells;
  unsigned char* result;
  U* bad;
  check(cudaMalloc(&source, rows * sizeof(Trial)));
  check(cudaMalloc(&cells, rows * 48));
  check(cudaMalloc(&result, data.size()));
  check(cudaMalloc(&bad, rows * sizeof(U)));
  check(cudaMemcpy(source, samples.data(), rows * sizeof(Trial), cudaMemcpyHostToDevice));
  check(cudaMemset(result, 0xa5, data.size()));
  check(cudaMemset(bad, 0xff, rows * sizeof(U)));
  collect<<<rows / threads, threads, shared>>>(source, cells, result, bad, all);
  check(cudaGetLastError());
  check(cudaMemcpy(data.data(), result, data.size(), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(faults.data(), bad, rows * sizeof(U), cudaMemcpyDeviceToHost));
  check(cudaFree(bad));
  check(cudaFree(result));
  check(cudaFree(cells));
  check(cudaFree(source));
#else
  std::vector<U128> cells(rows * 3);
  alignas(128) static unsigned char scratch[shared + 4096];
  emu::shared_region(scratch, sizeof(scratch));
  std::memset(data.data(), 0x5a, data.size());
  emu::run_grid(dim3(rows / threads), dim3(threads), shared, [&] {
    collect(samples.data(), cells.data(), data.data(), faults.data(), all);
  });
#endif
  save("relaxed.out", data);
  save("guards.out", faults);
  for (U i = 0; i != rows; ++i) {
    if (faults[i]) {
      std::fprintf(stderr, "lane %u: %u unexpected writes\n", i, faults[i]);
      return 4;
    }
  }
  std::printf("%u instruction observations, guards intact\n", rows * operations * 2);
}
