// SPDX-License-Identifier: Apache-2.0
// The answers of the emulator, by the same kernels and launches as device.cu.
#define CUDA_EMU_ENABLE_ADDRESS_SPACES
#define CUDA_EMU_ENABLE_CLOCK
#define CUDA_EMU_ENABLE_MEMCPY_ASYNC
#include "cuda_builtins.h"
#include <cuda_pipeline.h>
#include "kernels.h"
alignas(256) thread_local uint8_t smem[16384];

template <class T>
struct Buffer {
  T* d;
  size_t n;
  Buffer(size_t n, const T* from = nullptr) : d((T*)aligned_alloc(256, (n * sizeof(T) + 255) / 256 * 256)), n(n) {
    if (from) memcpy(d, from, n * sizeof(T));
    else memset(d, 0, n * sizeof(T));
  }
  void get(T* to) { memcpy(to, d, n * sizeof(T)); }
};
#define LAUNCH(kernel, blocks, threads, bytes, ...) \
  emu::shared_region(smem, sizeof smem), emu::run_grid({blocks, 1, 1}, {threads, 1, 1}, bytes, [&] { kernel(__VA_ARGS__); })
#include "answers.h"
