// SPDX-License-Identifier: Apache-2.0
// Every fragment, loaded and stored at 11 distances from an address on 64 bytes and with 11 strides. The same source for nvcc on a GB10 and for the emulator.
//   addresses from N      runs all cases from number N on, and ends with 9 after one that failed: a GB10 has no context after that
//   addresses but N...    runs all but these
//   addresses only N      runs this one
//   addresses each N...   in the emulator: that for each of these, in a process of its own, with a line before and after it
// Each case gives a line: number, name, way, distance, stride, error, digest of the registers or of the memory
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <set>
#ifndef __CUDACC__
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace nvcuda;
using namespace nvcuda::wmma;
#define BYTES 32768
#ifdef __CUDACC__
extern __shared__ uint8_t shared_bytes[];
#define LAUNCH(...) __VA_ARGS__<<<1, 32, BYTES>>>(way, m, distance, stride, out)
#else
#include "cuda_builtins.h"
alignas(128) static uint8_t shared_bytes[BYTES + 4096];
#define LAUNCH(...) emu::shared_region(shared_bytes, sizeof shared_bytes), emu::run_grid(1, 32, BYTES, [=] { __VA_ARGS__(way, m, distance, stride, out); })
#endif

typedef uint32_t Registers[8];
__device__ inline void to_shared(const uint8_t* m) {
  for (unsigned i = threadIdx.x; i < BYTES; i += 32) shared_bytes[i] = m[i];
  __syncwarp();
}
// way: 0 loads from global memory, 1 from shared memory, 2 stores into global memory, 3 into shared memory
template <class F, class P>
__global__ void factor(int way, uint8_t* m, unsigned distance, unsigned stride, Registers* out) {
  if (way & 1) to_shared(m);
  F f;
  load_matrix_sync(f, (const P*)((way & 1 ? shared_bytes : m) + distance), stride);
  uint32_t words[8] = {};
  memcpy(words, f.x, sizeof f.x);
  for (int i = 0; i < 8; i++) out[threadIdx.x][i] = words[i];
}
template <class F, class P, layout_t LAYOUT>
__global__ void sum(int way, uint8_t* m, unsigned distance, unsigned stride, Registers* out) {
  if (way & 1) to_shared(m);
  P* const p = (P*)((way & 1 ? shared_bytes : m) + distance);
  F f;
  uint32_t words[8] = {};
  if (way < 2) {
    load_matrix_sync(f, p, stride, LAYOUT);
    memcpy(words, f.x, sizeof f.x);
    for (int i = 0; i < 8; i++) out[threadIdx.x][i] = words[i];
    return;
  }
  for (int i = 0; i < 8; i++) words[i] = 0x01010101u * (threadIdx.x * 8 + i) ^ 0x00408010u;
  memcpy(f.x, words, sizeof f.x);
  store_matrix_sync(p, f, stride, LAYOUT);
  __syncwarp();
  if (way & 1)
    for (unsigned i = threadIdx.x; i < BYTES; i += 32) m[i] = shared_bytes[i];
}

struct Case {
  const char* name;
  void (*run)(int way, uint8_t* m, unsigned distance, unsigned stride, Registers* out);
  int ways, line, bits;
};
#define FACTOR(NAME, USE, M, N, K, T, P, LAYOUT, LINE, BITS) \
  {NAME " " #USE " " #LAYOUT, [](int way, uint8_t* m, unsigned distance, unsigned stride, Registers* out) { LAUNCH(factor<fragment<USE, M, N, K, T, LAYOUT>, P>); }, 2, LINE, BITS},
#define SUM(NAME, M, N, K, T, LAYOUT, LINE, BITS) \
  {NAME " accumulator " #LAYOUT, [](int way, uint8_t* m, unsigned distance, unsigned stride, Registers* out) { LAUNCH(sum<fragment<accumulator, M, N, K, T>, T, mem_##LAYOUT>); }, 4, LINE, BITS},
#define FACTORS(NAME, M, N, K, T, P, BITS)                    \
  FACTOR(NAME, matrix_a, M, N, K, T, P, row_major, K, BITS)   \
  FACTOR(NAME, matrix_a, M, N, K, T, P, col_major, M, BITS)   \
  FACTOR(NAME, matrix_b, M, N, K, T, P, row_major, N, BITS)   \
  FACTOR(NAME, matrix_b, M, N, K, T, P, col_major, K, BITS)
#define SUMS(NAME, M, N, K, T, BITS) SUM(NAME, M, N, K, T, row_major, N, BITS) SUM(NAME, M, N, K, T, col_major, M, BITS)
#define THREE_FACTORS(T, BITS) FACTORS(#T " 16x16x16", 16, 16, 16, T, T, BITS) FACTORS(#T " 32x8x16", 32, 8, 16, T, T, BITS) FACTORS(#T " 8x32x16", 8, 32, 16, T, T, BITS)
#define THREE_SUMS(T, BITS) SUMS(#T " 16x16x16", 16, 16, 16, T, BITS) SUMS(#T " 32x8x16", 32, 8, 16, T, BITS) SUMS(#T " 8x32x16", 8, 32, 16, T, BITS)
static const Case cases[] = {
  THREE_FACTORS(__half, 16) THREE_FACTORS(__nv_bfloat16, 16) THREE_FACTORS(uint8_t, 8) THREE_FACTORS(int8_t, 8)
  FACTORS("tf32 16x16x8", 16, 16, 8, precision::tf32, float, 32) FACTORS("double 8x8x4", 8, 8, 4, double, double, 64)
  FACTOR("s4 8x8x32", matrix_a, 8, 8, 32, experimental::precision::s4, void, row_major, 32, 4) FACTOR("s4 8x8x32", matrix_b, 8, 8, 32, experimental::precision::s4, void, col_major, 32, 4)
  FACTOR("u4 8x8x32", matrix_a, 8, 8, 32, experimental::precision::u4, void, row_major, 32, 4) FACTOR("u4 8x8x32", matrix_b, 8, 8, 32, experimental::precision::u4, void, col_major, 32, 4)
  FACTOR("b1 8x8x128", matrix_a, 8, 8, 128, experimental::precision::b1, void, row_major, 128, 1) FACTOR("b1 8x8x128", matrix_b, 8, 8, 128, experimental::precision::b1, void, col_major, 128, 1)
  THREE_SUMS(__half, 16) THREE_SUMS(float, 32) THREE_SUMS(int, 32) SUMS("double 8x8x4", 8, 8, 4, double, 64) SUMS("float 16x16x8", 16, 16, 8, float, 32) SUMS("int 8x8x32", 8, 8, 32, int, 32)
  SUMS("int 8x8x128", 8, 8, 128, int, 32)
};

static uint32_t digest(const void* p, size_t n) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)p)[i]) * 16777619u;
  return h;
}

static int run(int argc, char** argv);
int main(int argc, char** argv) {
#ifndef __CUDACC__
  if (argc > 1 && !strcmp(argv[1], "each")) {
    for (int i = 2; i < argc; i++) {
      printf("case %s\n", argv[i]);
      fflush(stdout);
      const pid_t child = fork();  // no launch has run, so there is no other thread
      if (!child) {
        dup2(1, 2);
        prctl(PR_SET_DUMPABLE, 0);  // no core file: that takes most of the time
        char only[] = "only";
        char* arguments[] = {argv[0], only, argv[i]};
        return run(3, arguments);
      }
      int status = 0;
      waitpid(child, &status, 0);
      printf("status %d\n", WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status));
    }
    return 0;
  }
#endif
  return run(argc, argv);
}
static int run(int argc, char** argv) {
  const bool from = argc == 3 && !strcmp(argv[1], "from"), only = argc == 3 && !strcmp(argv[1], "only");
  std::set<int> without;
  for (int i = 2; i < argc; i++) without.insert(atoi(argv[i]));
  uint8_t* m;
  Registers* out;
  if (argc < 2 || cudaMallocHost(&m, 2 * BYTES) || cudaMallocHost(&out, 1024)) return 3;
  static const unsigned distances[] = {0, 1, 2, 4, 8, 12, 16, 20, 24, 32, 48};
  int number = 0;
  for (const Case& c : cases)
    for (int way = 0; way < c.ways; way++)
      for (unsigned k = 0; k < 22; k++, number++) {
        const unsigned distance = k < 11 ? distances[k] : 0, stride = c.line + (k >= 11 ? k - 11 : c.bits < 8 ? 256 : 64);
        if (c.bits >= 8 && distance % (c.bits / 8)) continue;
        if (from ? number < *without.begin() : (without.count(number) != 0) != only) continue;
        for (int i = 0; i < 2 * BYTES; i++) m[i] = uint8_t(i * 37 + (i >> 8) * 11 + 5);
        memset(out, 0, 1024);
        c.run(way, m, distance, stride, out);
        const int error = cudaDeviceSynchronize();
        printf("%d %s %d %u %u %d %08x\n", number, c.name, way, distance, stride, error, error ? 0 : way < 2 ? digest(out, 1024) : digest(m, BYTES));
        fflush(stdout);
        if (error) return 9;
      }
  return 0;
}
