// SPDX-License-Identifier: Apache-2.0
// Shared memory with a size of its own, warps, and what the device says about itself. This file is in an archive
#include "device.h"

__global__ void count(const unsigned char* in, int n, unsigned* bins) {
  __shared__ unsigned mine[256];
  mine[threadIdx.x] = 0;
  __syncthreads();
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) atomicAdd(&mine[in[i]], 1u);
  __syncthreads();
  atomicAdd(&bins[threadIdx.x], mine[threadIdx.x]);
}
__global__ void votes(unsigned* out) {
  const unsigned odd = __ballot_sync(0xffffffffu, threadIdx.x % 3 == 1);
  out[threadIdx.x] = __popc(odd & (1u << (threadIdx.x & 31)) - 1) + (__shfl_xor_sync(0xffffffffu, threadIdx.x, 5) << 8);
}

void histogram() {
  std::vector<unsigned char> text(100000);
  unsigned x = 1;
  for (auto& c : text) x = x * 69069 + 1, c = x >> 24 & x >> 16;
  Array<unsigned char> in(text);
  Array<unsigned> bins(256), out(64);
  count<<<5, 256>>>(in.at, in.n, bins.at);
  line("histogram", bins.host(), cudaGetLastError());
  votes<<<1, 64>>>(out.at);
  line("votes", out.host(), cudaGetLastError());
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  int warp = 0, blocks = 0;
  cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, votes, 256, 4096);
  printf("sm_%d%d, warps of %d, %d processors, %d blocks\n", p.major, p.minor, warp, p.multiProcessorCount, blocks);
}
