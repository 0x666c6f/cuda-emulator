// SPDX-License-Identifier: Apache-2.0
// Cooperative launches of kernel.cu, with nvcc on a device or in the emulator, and their words.
#include "kernel.cu"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <vector>

struct Shape { uint32_t x, y, z, threads, rounds; };
static const Shape kShapes[] = {{2, 1, 1, 32, 2}, {2, 1, 1, 256, 9}, {1, 1, 1, 64, 3}, {5, 1, 1, 96, 8}, {2, 3, 2, 64, 6}};

int main() {
#ifndef __NVCC__
  alignas(128) static thread_local unsigned char region[8192];
  const auto ready = [] { emu::shared_region(region, sizeof region); };
  ready();
  emu::blocks_together(12, ready);
#endif
  for (const Shape& s : kShapes)
    for (int part = 0; part < 2; ++part) {
      const size_t all = size_t(s.x) * s.y * s.z * s.threads;
      std::vector<uint32_t> host(2 * all);
#ifdef __NVCC__
      uint32_t *words, *out, n = s.rounds;
      if (cudaMalloc(&words, 4 * all) != cudaSuccess || cudaMalloc(&out, 8 * all) != cudaSuccess) return 3;
      if (cudaMemset(words, 0, 4 * all) != cudaSuccess) return 3;
      void* args[] = {&words, &out, &n};
      if (cudaLaunchCooperativeKernel(part ? parts : rounds, dim3(s.x, s.y, s.z), dim3(s.threads), args, 0, 0) != cudaSuccess) return 4;
      if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(host.data(), out, 8 * all, cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
      cudaFree(words), cudaFree(out);
#else
      std::vector<uint32_t> words(all);
#ifdef CUDA_EMU_SHARED_RACES
      emu::register_global_memory(words.data(), 4 * all);
#endif
      emu::run_cooperative_grid(dim3(s.x, s.y, s.z), s.threads, 64, [&] { part ? parts(words.data(), host.data(), s.rounds) : rounds(words.data(), host.data(), s.rounds); });
#ifdef CUDA_EMU_SHARED_RACES
      emu::clear_global_memory();
#endif
#endif
      fwrite(host.data(), 4, host.size(), stdout);
    }
  return fflush(stdout) != 0;
}
