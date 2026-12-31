// SPDX-License-Identifier: Apache-2.0
// Mistakes at generic addresses, and a message from one warp to another that an order makes safe or does not
#include <cstdio>
#include <cstring>
#include "cuda_runtime.h"
#include "ptx_traps.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

__global__ void mistake(unsigned* word, int which) {
  unsigned v = 1, mine[2] = {1, 2}; unsigned long long wide = 0;
  __shared__ unsigned box[4];
  if (which == 0) asm volatile("atom.add.relaxed.gpu.u32 %0, [%1], %2;" : "=r"(v) : "l"((char*)word + 2), "r"(1) : "memory");
  if (which == 1) asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(wide) : "l"((char*)word + 4) : "memory");
  if (which == 2) asm volatile("st.release.cta.u32 [%0], %1;" :: "l"((unsigned*)nullptr), "r"(v) : "memory");
  if (which == 3) asm volatile("atom.exch.acq_rel.cta.b32 %0, [%1], %2;" : "=r"(v) : "l"(mine), "r"(1) : "memory");
  if (which == 4) asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(v) : "l"((unsigned*)emu::B.sm + 16) : "memory");
  if (which == 5) {  // none: the lane's own memory has loads and stores, and shared memory all
    asm volatile("st.volatile.u32 [%0], %1;" :: "l"(mine), "r"(7) : "memory"); asm volatile("ld.volatile.u32 %0, [%1];" : "=r"(v) : "l"(mine) : "memory");
    asm volatile("atom.max.release.cluster.u32 %0, [%1], %2;" : "=r"(mine[1]) : "l"(box), "r"(v) : "memory");
    word[threadIdx.x] = v;
  }
}
template <int How> __global__ void message(unsigned* data, unsigned* flag, unsigned* out) {
  unsigned seen = 0;
  if (threadIdx.x == 0) {
    data[0] = 41;
    if (How == 0) asm volatile("st.release.cta.u32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
    if (How == 1) asm volatile("st.relaxed.cta.u32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
    if (How == 2) asm volatile("red.or.release.gpu.b32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
  }
  if (threadIdx.x == 32) {
    while (!seen) {
      if (How == 2) asm volatile("atom.cas.acquire.gpu.b32 %0, [%1], %2, %3;" : "=r"(seen) : "l"(flag), "r"(1), "r"(1) : "memory");
      else asm volatile("ld.acquire.cta.u32 %0, [%1];" : "=r"(seen) : "l"(flag) : "memory");
      emu::sleep_lane(20);  // __nanosleep
    }
    out[0] = data[0] + 1;
  }
}

int main(int, char** argv) {
  alignas(128) static unsigned char region[65536]; emu::shared_region(region, sizeof region);
  unsigned* m; cudaMalloc(&m, 1024); cudaMemset(m, 0, 1024); const char* mode = argv[1];
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(m, 1024);
#endif
  if (!strcmp(mode, "release")) emu::run_grid({1}, {64}, 0, [&] { message<0>(m, m + 1, m + 2); });
  else if (!strcmp(mode, "relaxed")) emu::run_grid({1}, {64}, 0, [&] { message<1>(m, m + 1, m + 2); });
  else if (!strcmp(mode, "atomics")) emu::run_grid({1}, {64}, 0, [&] { message<2>(m, m + 1, m + 2); });
  else emu::run_grid({1}, {32}, 0, [&] { mistake(m, atoi(mode)); });
  unsigned v[3]; cudaMemcpy(v, m, 12, cudaMemcpyDeviceToHost); printf("%u\n", v[2]);
}
