// Regression check: `extern "C" __global__ void` declarations compile and run.
#include "api.h"
#include "cuda_builtins.h"

#include <cstdio>

alignas(128) thread_local uint8_t shared[4096];

extern "C" __global__ void ext_c_kernel(const uint32_t* in, uint32_t* out) {
  if (threadIdx.x < 32) out[threadIdx.x] = in[threadIdx.x] + 1u;
}

int main() {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  uint32_t in[32], out[32] = {};
  for (uint32_t i = 0; i < 32; ++i) in[i] = 100u + i;
  emu::run_grid(1, 32, 0, [&] { ext_c_kernel(in, out); });
  for (uint32_t i = 0; i < 32; ++i) {
    if (out[i] != 101u + i) {
      fprintf(stderr, "ext_c_kernel mismatch at %u\n", i);
      return 1;
    }
  }
  return 0;
}
