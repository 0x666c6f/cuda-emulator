/* Each block adds up 64 numbers: a warp by shuffles, the two warps through shared memory. */
#include <cuda_runtime.h>
#include <stdint.h>

extern __shared__ uint32_t warp_sum[];

__global__ void block_sum(const uint32_t* in, uint32_t* out) {
  uint32_t v = in[blockIdx.x * blockDim.x + threadIdx.x];
  for (uint32_t o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if (threadIdx.x % 32 == 0) warp_sum[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x == 0) out[blockIdx.x] = warp_sum[0] + warp_sum[1];
}
