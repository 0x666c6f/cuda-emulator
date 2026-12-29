// SPDX-License-Identifier: Apache-2.0
// Manual capture on a GB10, without the emulator: kernels.h with nvcc's own mma.h. README.md has the commands.
//   capture OUT [SEED]     OUT gets the bytes of every result in order
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error this capture needs a GB10: -gencode arch=compute_121a,code=sm_121a
#endif

static FILE* file;
static void ok(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}
static void* memory(size_t bytes) {
  void* p;
  ok(cudaMallocHost(&p, bytes));
  return p;
}
static void result(const char*, const void* words, size_t bytes) { std::fwrite(words, 1, bytes, file); }
#define PLAIN(...) __VA_ARGS__
#define LAUNCH(KERNEL, BLOCKS, THREADS, ARGUMENTS)     \
  PLAIN KERNEL<<<BLOCKS, THREADS>>>ARGUMENTS;          \
  ok(cudaGetLastError());                              \
  ok(cudaDeviceSynchronize())
#include "all.h"

int main(int argc, char** argv) {
  cudaDeviceProp p{};
  ok(cudaGetDeviceProperties(&p, 0));
  if (argc < 2 || !std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  run_all(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 0);
  if (std::fclose(file)) return 7;
  std::printf("%s, compute capability %d.%d\n", p.name, p.major, p.minor);
}
