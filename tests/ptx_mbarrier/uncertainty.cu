// SPDX-License-Identifier: Apache-2.0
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

using U = uint32_t;
using L = uint64_t;
struct Input { U count, drop; };
struct Output { L before, after; U pending, complete; };
constexpr U rows = 1u << 20;
constexpr U width = 128;

__global__ void panel(const Input* in, Output* out) {
  extern __shared__ __align__(16) L barriers[];
  const U slot = threadIdx.x, id = blockIdx.x * width + slot;
  const U addr = U(__cvta_generic_to_shared(barriers + slot));
  const U n = in[id].count;
  Output r{};
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(addr), "r"(n) : "memory");
  if (n > 1) {
    if (in[id].drop) {
      asm volatile("mbarrier.arrive_drop.noComplete.shared.b64 %0, [%1], %2;"
                   : "=l"(r.before) : "r"(addr), "r"(1u) : "memory");
    } else {
      asm volatile("mbarrier.arrive.noComplete.shared.b64 %0, [%1], %2;"
                   : "=l"(r.before) : "r"(addr), "r"(1u) : "memory");
    }
    asm("mbarrier.pending_count.b64 %0, %1;" : "=r"(r.pending) : "l"(r.before));
  }
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(r.after) : "r"(addr) : "memory");
  asm volatile("{ .reg .pred %%p; mbarrier.test_wait.shared.b64 %%p, [%1], %2;"
               " selp.b32 %0, 1, 0, %%p; }" : "=r"(r.complete) : "r"(addr), "l"(r.after) : "memory");
  asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(addr) : "memory");
  out[id] = r;
}

#ifndef __CUDACC__
alignas(16) thread_local L barriers[width + 512];
#else
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr,"%s\n",cudaGetErrorString(v));
  std::exit(2);
}
#endif

int main(int argc, char**) {
  std::vector<Input> in(rows);
  std::vector<Output> out(rows);
  const bool second = argc > 1;
  for (U i = 0; i < rows; ++i) {
    const U count = second ? (i * 533017u + 7919u) & (rows - 1u) : i;
    const U drop = (count & 1u) ^ unsigned(second);
    in[i] = {count ? count : 1, argc > 2 && drop ? 0x68479ba7u : drop};
  }
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name,"GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n",p.name,p.major,p.minor,CUDART_VERSION);
  Input* src;
  Output* dst;
  check(cudaMalloc(&src, sizeof(Input)*rows));
  check(cudaMalloc(&dst, sizeof(Output)*rows));
  check(cudaMemcpy(src,in.data(),sizeof(Input)*rows,cudaMemcpyHostToDevice));
  panel<<<rows/width,width,width*sizeof(L)>>>(src,dst);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(),dst,sizeof(Output)*rows,cudaMemcpyDeviceToHost));
  check(cudaFree(src));
  check(cudaFree(dst));
#else
  emu::shared_region(barriers,sizeof(barriers));
  emu::run_grid(rows/width,width,width*sizeof(L),[&] { panel(in.data(),out.data()); });
#endif
  FILE* a = fopen("counts.in","wb");
  FILE* b = fopen("counts.out","wb");
  if (!a || !b || fwrite(in.data(),sizeof(Input),rows,a) != rows ||
      fwrite(out.data(),sizeof(Output),rows,b) != rows || fclose(a) || fclose(b)) return 3;
  puts("values captured");
  return 0;
}
