// SPDX-License-Identifier: Apache-2.0
// There and back for a place in the shared memory of another block of the cluster. For nvcc on a device and for the emulator.
#include <stdint.h>
#include <stdio.h>
#ifdef CUDA_EMU_NVCC
#include "launch_ex.h"
#endif

__cluster_dims__(2) __global__ void peers(uint32_t* out) {
  __shared__ uint32_t s[96];
  const int t = threadIdx.x, me = blockIdx.x * 96 + t;
  s[t] = me * 0x9E3779B1u;
  __cluster_barrier_arrive(), __cluster_barrier_wait();
  uint32_t* const other = (uint32_t*)__cluster_map_shared_rank(s, blockIdx.x % 2 ^ 1) + (t * 7 + 3) % 96;
  uint32_t* const back = (uint32_t*)__cvta_shared_to_generic(__cvta_generic_to_shared(other));
  uint32_t* const low = (uint32_t*)__cvta_shared_to_generic((uint32_t)__cvta_generic_to_shared(other));
  out[2 * me] = (back == other) | (low == other) << 1;
  out[2 * me + 1] = *back;
  __cluster_barrier_arrive(), __cluster_barrier_wait();
}

int main() {
  enum { kBlocks = 6, kWords = 2 * 96 * kBlocks };
  static uint32_t host[kWords];
#ifdef CUDA_EMU_NVCC
  alignas(128) static thread_local unsigned char region[4096];
  emu::blocks_together(4, [] { emu::shared_region(region, sizeof region); });
  cudaLaunchConfig_t config = {};
  config.gridDim = kBlocks, config.blockDim = 96;
  if (cudaLaunchKernelEx(&config, peers, host) != cudaSuccess) return 5;
#else
  uint32_t* p;
  if (cudaMalloc(&p, sizeof host) != cudaSuccess) return 3;
  peers<<<kBlocks, 96>>>(p);
  if (cudaGetLastError() != cudaSuccess || cudaMemcpy(host, p, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host, 1, sizeof host, stdout);
  return fflush(stdout) != 0;
}
