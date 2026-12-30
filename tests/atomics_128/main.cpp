// SPDX-License-Identifier: Apache-2.0
// The words of kernel.cu on stdout.
#include <stdint.h>
#include <stdio.h>
#include <vector>
#ifdef CUDA_EMU_NVCC
alignas(128) static thread_local unsigned char room[64 * 48 + 4096];
#endif
#include "kernel.cu"

int main() {
  constexpr size_t all = size_t(KINDS) * 2 * FUNCTIONS * CASES * BLOCKS * THREADS * WORDS;
  std::vector<uint64_t> host(all + 2);
#ifdef CUDA_EMU_NVCC
  emu::shared_region(room, sizeof room);
  alignas(16) static uint64_t memory[6 * BLOCKS * THREADS], count[2];
  count[0] = ~0ull - 99, count[1] = 41;
  uint64_t* const out = host.data();
  emu::run_grid(BLOCKS, THREADS, SMEM, [&] { alone(memory, out); });
  emu::run_grid(BLOCKS, THREADS, 0, [&] { together((unsigned __int128*)count); });
  host[all] = count[0], host[all + 1] = count[1];
#else
  uint64_t *memory, *out, *count, start[2] = {~0ull - 99, 41};
  if (cudaMalloc(&memory, 48 * BLOCKS * THREADS) != cudaSuccess || cudaMalloc(&out, 8 * all) != cudaSuccess || cudaMalloc(&count, 16) != cudaSuccess) return 3;
  cudaMemcpy(count, start, 16, cudaMemcpyHostToDevice);
  alone<<<BLOCKS, THREADS, SMEM>>>(memory, out);
  together<<<BLOCKS, THREADS>>>((unsigned __int128*)count);
  if (cudaMemcpy(host.data(), out, 8 * all, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemcpy(&host[all], count, 16, cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
#endif
  fwrite(host.data(), 8, host.size(), stdout);
  return fflush(stdout) != 0;
}
