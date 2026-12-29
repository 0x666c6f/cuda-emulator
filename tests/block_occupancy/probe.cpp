// SPDX-License-Identifier: Apache-2.0
// Compile this file with nvcc for the capture, or with a C++17 compiler for replay.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#ifdef __CUDACC__
#include <cuda_runtime.h>
__global__ void empty() {}
static_assert(cudaOccupancyDefault == 0 && cudaOccupancyDisableCachingOverride == 1);
static_assert(cudaSuccess == 0 && cudaErrorInvalidValue == 1);
#else
#include "model.h"
#endif

namespace {
constexpr int standard = 49152, optin = 101376;
int initial = -99;
#ifndef __CUDACC__
block_test::Model model;
#endif

// Exercise both the const void* entry points and the typed C++ overloads.
void query(int limit, int threads, std::size_t bytes, bool with_flags,
           unsigned flags = 0, bool typed = false) {
  int count = initial;
#ifdef __CUDACC__
  auto call = [&](auto func) {
    return with_flags
        ? cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&count, func, threads, bytes, flags)
        : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count, func, threads, bytes);
  };
  const auto status = typed ? call(empty) : call(reinterpret_cast<const void *>(empty));
  const auto peek = cudaPeekAtLastError();
  const auto taken = cudaGetLastError();
  const auto clear = cudaPeekAtLastError();
#else
  const auto status = with_flags ? model.with_flags(count, threads, bytes, flags)
                                 : model.basic(count, threads, bytes);
  const auto peek = model.peek();
  const auto taken = model.take();
  const auto clear = model.peek();
#endif
  std::printf("%s %d %d %zu %u %d %d %d %d %d\n",
              typed ? (with_flags ? "TF" : "TB") : (with_flags ? "F" : "B"),
              limit, threads, bytes, flags, int(status), count, int(peek), int(taken), int(clear));
}

void compare(int limit, int threads, std::size_t bytes) {
  query(limit, threads, bytes, false);
  query(limit, threads, bytes, true, 0);
  query(limit, threads, bytes, true, 1);
}

void sweep(int limit) {
  // Check either side of the current function limit and the two-block cutoff.
  for (int threads : {32, 513, 1024})
    for (int boundary : {standard, 50176, optin})
      for (int delta : {-1, 0, 1}) compare(limit, threads, boundary + delta);

  for (int threads : {-1, 0, 32, 1025})
    for (int bytes : {0, limit + 1}) {
      query(limit, threads, bytes, false, 0, true);
      for (unsigned flags : {0u, 1u, 2u, 3u, 4u, 0x80000000u, 0xffffffffu}) {
        query(limit, threads, bytes, true, flags);
        query(limit, threads, bytes, true, flags, true);
      }
    }
}
}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--alternate")) initial = 1234567;
#ifndef __CUDACC__
  else if (argc == 2 && !std::strcmp(argv[1], "--seed")) model.max_threads = 1023;
#endif
  else if (argc != 1) return 2;

#ifdef __CUDACC__
  cudaDeviceProp p{};
  cudaFuncAttributes a{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || !std::strstr(p.name, "GB10") ||
      p.major != 12 || p.minor != 1 || cudaFuncGetAttributes(&a, empty) != cudaSuccess ||
      a.numRegs != 4 || a.sharedSizeBytes != 0 || a.maxThreadsPerBlock != 1024 ||
      a.maxDynamicSharedSizeBytes != standard) {
    std::fprintf(stderr, "expected the GB10 empty-kernel profile (regs=%d, max=%d, dynamic=%d)\n",
                 a.numRegs, a.maxThreadsPerBlock, a.maxDynamicSharedSizeBytes);
    return 3;
  }
#endif

  for (int threads : {-1, 0, 1, 1536, 2048}) compare(standard, threads, 0);
  for (int warp = 1; warp <= 32; ++warp)
    for (int delta : {-1, 0, 1}) compare(standard, 32 * warp + delta, 0);
  // Cross allocation transitions with one warp so threads cannot hide them.
  for (int blocks = 3; blocks <= 24; ++blocks) {
    const int boundary = (102400 / blocks / 128) * 128 - 1024;
    for (int delta : {-1, 0, 1}) compare(standard, 32, boundary + delta);
  }
  for (int threads : {1, 65, 129, 256, 511, 769})
    for (int bytes : {1, 127, 128, 129, 4096, 8192, 24576}) compare(standard, threads, bytes);
  sweep(standard);
#ifdef __CUDACC__
  if (cudaFuncSetAttribute(empty, cudaFuncAttributeMaxDynamicSharedMemorySize, optin) != cudaSuccess ||
      cudaFuncGetAttributes(&a, empty) != cudaSuccess || a.maxDynamicSharedSizeBytes != optin)
    return 4;
#else
  model.dynamic_limit = optin;
#endif
  sweep(optin);
}
