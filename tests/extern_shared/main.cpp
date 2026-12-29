// SPDX-License-Identifier: Apache-2.0
// Launches the kernels of kernel.cu: with nvcc on a device, else in the emulator, to which nobody gives a shared region here.
// A number: so many blocks side by side. "own": the caller gives a region too, which must stop.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "kernel.cu"

static void show(const char* name, const std::vector<uint32_t>& got) {
  uint64_t h = 0xCBF29CE484222325u;
  for (uint32_t w : got)
    for (int k = 0; k < 4; ++k) h = (h ^ (w >> (8 * k) & 255u)) * 0x100000001B3u;
  printf("%s: %zu words, %016llx, first %08x last %08x\n", name, got.size(), (unsigned long long)h, got.front(), got.back());
}

int main(int argc, char** argv) {
#ifndef CUDA_EMU_NVCC
#define LAUNCH(name, kernel, blocks, threads, shared, ...)                                              \
  {                                                                                                   \
    std::vector<uint32_t> got((blocks) * (threads));                                                  \
    uint32_t* out;                                                                                    \
    if (cudaMalloc(&out, 4 * got.size()) != cudaSuccess) return 1;                                    \
    /* a device needs this for more than 48 KB */                                                     \
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) != cudaSuccess) return 1; \
    kernel<<<blocks, threads, shared>>>(out ARGUMENTS(__VA_ARGS__));                                  \
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 1;        \
    if (cudaMemcpy(got.data(), out, 4 * got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return 1; \
    cudaFree(out);                                                                                    \
    show(name, got);                                                                                  \
  }
#else
  alignas(128) static unsigned char own[8192];
  if (argc > 1 && !strcmp(argv[1], "own")) emu::shared_region(own, sizeof own);
  if (argc > 1) emu::blocks_together(uint32_t(atoi(argv[1])));
#define LAUNCH(name, kernel, blocks, threads, shared, ...)                                               \
  {                                                                                                    \
    std::vector<uint32_t> got((blocks) * (threads));                                                   \
    uint32_t* out = got.data();                                                                        \
    emu::run_grid(blocks, threads, shared, [=] { kernel(out ARGUMENTS(__VA_ARGS__)); });                 \
    show(name, got);                                                                                   \
  }
#endif
#define ARGUMENTS(...) __VA_ARGS__
#include "launches.h"
  return 0;
}
