// SPDX-License-Identifier: Apache-2.0
// The same legal instruction using all asm and volatile keyword spellings.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

namespace {
using U = uint32_t;
using H = uint16_t;
constexpr U rows = 65536, forms = 12;

__device__ H read_word(U row, U col, U& reads) {
  ++reads;
  return H(row + 5741 * col);
}

__global__ void aliases(U* result) {
  for (U i = blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += gridDim.x * blockDim.x) {
    U reads = 0, writes = 0;
    U* dest = result + i * (forms + 2);
#define STEP(n, spelling) spelling("cvt.u32.u16 %0,%1;" : "=r"(dest[writes++]) : "h"(read_word(i, n, reads)))
    STEP(0, asm);
    STEP(1, asm volatile);
    STEP(2, asm __volatile);
    STEP(3, asm __volatile__);
    STEP(4, __asm);
    STEP(5, __asm volatile);
    STEP(6, __asm __volatile);
    STEP(7, __asm __volatile__);
    STEP(8, __asm__);
    STEP(9, __asm__ volatile);
    STEP(10, __asm__ __volatile);
    STEP(11, __asm__ __volatile__);
#undef STEP
    dest[forms] = reads;
    dest[forms + 1] = writes;
  }
}

#ifdef __CUDACC__
void okay(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(2);
  }
}
#endif
}  // namespace

int main() {
  std::vector<U> result(rows * (forms + 2), 0xababababu);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  okay(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 3;
  U* device;
  const size_t bytes = result.size() * sizeof(U);
  okay(cudaMalloc(&device, bytes));
  okay(cudaMemset(device, 0x76, bytes));
  aliases<<<512, 128>>>(device);
  okay(cudaGetLastError());
  okay(cudaMemcpy(result.data(), device, bytes, cudaMemcpyDeviceToHost));
  okay(cudaFree(device));
#else
  alignas(128) static thread_local U shared[4096];
  emu::shared_region(shared, sizeof(shared));
  emu::run_grid(dim3(1), dim3(128), 0, [&] { aliases(result.data()); });
#endif
  FILE* f = std::fopen("aliases.out", "wb");
  if (!f || std::fwrite(result.data(), sizeof(U), result.size(), f) != result.size() || std::fclose(f)) return 4;
  for (U i = 0; i < rows; ++i) {
    for (U j = 0; j < forms + 2; ++j) {
      const U expected = j < forms ? (i + 5741 * j) % rows : forms;
      if (result[i * (forms + 2) + j] != expected) return 5;
    }
  }
  std::printf("%u words, operands evaluated once\n", rows * (forms + 2));
}
