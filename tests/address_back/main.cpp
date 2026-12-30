// SPDX-License-Identifier: Apache-2.0
// Launches the kernels of kernel.cu, with nvcc on a device or in the emulator, and prints their words. The emulator: a number is so many blocks side by side.
#include "kernel.cu"

#include <stdio.h>
#include <stdlib.h>
#include <vector>

static const int kShapes[][2] = {{1, 32}, {5, 96}, {3, 256}};
#ifndef CUDA_EMU_NVCC
template <class T> struct Memory {
  T* p;
  size_t n;
  explicit Memory(size_t n) : n(n) { if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) exit(3); }
  void print() {
    std::vector<T> host(n);
    if (cudaGetLastError() != cudaSuccess || cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) exit(4);
    fwrite(host.data(), sizeof(T), n, stdout), cudaFree(p);
  }
};
#define LAUNCH(blocks, threads, shared, kernel, ...) kernel<<<blocks, threads, shared>>>(__VA_ARGS__)
#else
template <class T> struct Memory {
  std::vector<T> host;
  T* p;
  explicit Memory(size_t n) : host(n), p(host.data()) {}
  void print() { fwrite(p, sizeof(T), host.size(), stdout); }
};
#define LAUNCH(blocks, threads, shared, kernel, ...) emu::run_grid(blocks, threads, shared, [&] { kernel(__VA_ARGS__); })
alignas(128) thread_local unsigned char of_the_launch[8 * 256 + 4096];
#endif

int main(int argc, char** argv) {
#ifdef CUDA_EMU_NVCC
  const auto region = [] { emu::shared_region(of_the_launch, sizeof of_the_launch); };
  region();
  if (argc > 1) emu::blocks_together(uint32_t(atoi(argv[1])), region);
#endif
  for (const auto& [blocks, threads] : kShapes) {
    const int all = blocks * threads;
    Memory<uint32_t> a(size_t(all) * OBJECTS * COLUMNS), b(all), c(size_t(all) * KINDS * VOTES);
    Memory<double> global(all + 1);
    LAUNCH(blocks, threads, 8 * threads, spaces, a.p, global.p);
    LAUNCH(blocks, threads, threads, handed, b.p);
    LAUNCH(blocks, threads, 0, old_names, c.p);
    a.print(), b.print(), c.print();
  }
  return fflush(stdout) != 0;
}
