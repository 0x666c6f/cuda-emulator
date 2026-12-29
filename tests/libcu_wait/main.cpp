// SPDX-License-Identifier: Apache-2.0
// main.cpp KIND SHAPE PUBLISH [TOGETHER]: one launch, its words on stdout. The emulator also says on stderr how many lanes had to wait.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#ifdef CUDA_EMU_NVCC
alignas(128) static thread_local unsigned char room[128 + 4 * 256 + 4096];
static uint64_t looked = 0, waited = 0;
#define LOOKED(ready) (++looked, waited += !(ready))
#endif
#include "kernel.cu"

int main(int argc, char** argv) {
  if (argc < 4) return 9;
  static const int shapes[][2] = {{1, 32}, {3, 96}, {2, 256}};
  const int kind = atoi(argv[1]) & 3, shape = atoi(argv[2]) % 3, publish = atoi(argv[3]), blocks = shapes[shape][0], threads = shapes[shape][1];
  const size_t words = size_t(blocks) * threads * kRounds, smem = 128 + 4 * threads;
  std::vector<uint32_t> host(words);
#ifdef CUDA_EMU_NVCC
  const auto ready = [] { emu::shared_region(room, sizeof room); };
  ready();
  if (argc > 4) emu::blocks_together(atoi(argv[4]), ready, argc > 5 ? atoi(argv[5]) : 20000);
  uint32_t* const out = host.data();
  emu::run_grid(blocks, threads, smem, [&] { kind == 0 ? atomic_wait(out, publish) : kind == 1 ? latch_wait(out, publish) : kind == 2 ? semaphore_wait(out, publish) : barrier_wait(out, publish); });
  fprintf(stderr, "%llu of %llu lanes had to wait\n", (unsigned long long)waited, (unsigned long long)looked);
#else
  if (!publish) return 8;  // it would never end
  uint32_t* out;
  if (cudaMalloc(&out, 4 * words) != cudaSuccess) return 3;
  if (kind == 0) atomic_wait<<<blocks, threads, smem>>>(out, 1);
  if (kind == 1) latch_wait<<<blocks, threads, smem>>>(out, 1);
  if (kind == 2) semaphore_wait<<<blocks, threads, smem>>>(out, 1);
  if (kind == 3) barrier_wait<<<blocks, threads, smem>>>(out, 1);
  if (cudaGetLastError() != cudaSuccess || cudaMemcpy(host.data(), out, 4 * words, cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
#endif
  fwrite(host.data(), 4, words, stdout);
  return fflush(stdout) != 0;
}
