/* Turns the 32 words of each block around, through shared memory. Then pairs.cpp works on the result.
 * Standard input is the whole arena before the launches, standard output the arena behind them. */
#include "api.h"
#include "cuda_builtins.h"

void launch_pairs(const uint32_t* in, uint32_t* out); /* pairs.cpp */

constexpr size_t kShared = 32 * sizeof(uint32_t);
alignas(128) static __shared__ uint32_t slots[(kShared + 4096) / sizeof(uint32_t)];

__global__ void reverse(const uint32_t* in, uint32_t* out) {
  const uint32_t first = blockIdx.x * blockDim.x;
  slots[threadIdx.x] = in[first + threadIdx.x];
  __syncthreads();
  out[first + threadIdx.x] = slots[31 - threadIdx.x];
}

int main() {
  /* In words: guard 16, input 64, guard 16, reversed 64, guard 16, pairs 64, guard 16. */
  static uint32_t arena[256];
  if (fread(arena, 1, sizeof arena, stdin) != sizeof arena) return 2;

  emu::require_build();
  emu::shared_region(slots, sizeof slots);
  emu::run_grid(2, 32, kShared, [&] { reverse(arena + 16, arena + 96); });
  launch_pairs(arena + 96, arena + 176);

  return fwrite(arena, 1, sizeof arena, stdout) == sizeof arena && fflush(stdout) == 0 ? 0 : 3;
}
