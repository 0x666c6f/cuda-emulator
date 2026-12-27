/* Each lane takes the word of its neighbour, by a shuffle. */
#include "api.h"
#include "cuda_builtins.h"

alignas(128) static __shared__ uint32_t unused[4096 / sizeof(uint32_t)]; /* the emulator's own guard */

__global__ void pairs(const uint32_t* in, uint32_t* out) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = __shfl_xor_sync(0xFFFFFFFFu, in[i], 1);
}

void launch_pairs(const uint32_t* in, uint32_t* out) {
  emu::require_build();
  emu::shared_region(unused, sizeof unused);
  emu::run_grid(2, 32, 0, [&] { pairs(in, out); });
}
