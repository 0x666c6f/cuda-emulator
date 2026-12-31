// SPDX-License-Identifier: Apache-2.0
// Lane 0 waits with an __nv_atomic function for a word that lane 32, of the other warp, sets. On a device the warps run side by side; the emulator has
// to give the other warp a turn while lane 0 finds the same word again and again. Synthetic, on the CPU: no claim about a device's order or time.
#include <cstdio>
#include <cstring>
#include "cuda_runtime.h"

__global__ void wait(unsigned* flag, unsigned* out, int how) {
  if (threadIdx.x == 0) {
    unsigned seen = 0, want = 1;
    if (how == 0) while (!(seen = __nv_atomic_load_n(flag, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_BLOCK))) {}
    if (how == 1) { while (!__nv_atomic_compare_exchange_n(flag, &want, 2u, false, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_BLOCK)) want = 1; seen = want; }
    if (how == 2) while (!(seen = __nv_atomic_exchange_n(flag, 0u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_BLOCK))) {}
    out[0] = seen + out[1];
  }
  if (threadIdx.x == 32) {
    out[1] = 41;
    __nv_atomic_store_n(flag, 1u, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_BLOCK);
  }
}

int main(int argc, char** argv) {
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
  const int how = argc > 1 ? atoi(argv[1]) : 0;
  unsigned* m;
  if (cudaMalloc(&m, 64) != cudaSuccess) return 3;
  cudaMemset(m, 0, 64);
  emu::run_grid({1}, {64}, 0, [&] { wait(m, m + 1, how); });
  unsigned v[3];
  cudaMemcpy(v, m, sizeof v, cudaMemcpyDeviceToHost);
  printf("%u\n", v[1]);
  return v[1] == 42 ? 0 : 1;
}
