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
constexpr U rounds = 16, blocks = 7, forms = 48;
constexpr U sizes[] = {32, 64, 96, 256, 512, 1024};
struct Input { U value, predicate; };
struct Output { U x[forms][2]; };
static_assert(sizeof(Input) == 8 && sizeof(Output) == 8 * forms);

__global__ void sweep(const Input* in, Output* out) {
  __shared__ U scratch[1024];
  const U thread = threadIdx.x, n = blockDim.x;
  for (U turn = 0; turn < rounds; ++turn) {
    const U i = (turn * blocks + blockIdx.x) * n + thread;
    const U value = in[i].value, p = in[i].predicate;
    Output& dst = out[i];
    for (U j = 0; j < forms; ++j) {
      const U id = (turn * 5 + j + blockIdx.x) % 16;
      const U source = (thread + n / 2 + j * 7 + turn) % n;
      scratch[thread] = value ^ (j * 0x9e3779b9u);
      U result = id;
#ifdef NATIVE
      switch (j % 8) {
        case 0: __barrier_sync(id); break;
        case 1: __barrier_sync_count(id, n); break;
        case 2: result = syncthreads_count(p != 0); break;
        case 3: result = syncthreads_count(p == 0); break;
        case 4: result = syncthreads_and(p != 0); break;
        case 5: result = syncthreads_and(p == 0); break;
        case 6: result = syncthreads_or(p != 0); break;
        case 7: result = syncthreads_or(p == 0); break;
      }
#else
#define VOTE(NAME, ARGS) \
  asm volatile("{ .reg .pred p; .reg .pred v; setp.ne.u32 p,%1,0; " NAME " v,%2," ARGS \
               "; selp.u32 %0,1,0,v; }" : "=r"(result) : "r"(p), "r"(id), "r"(n) : "memory")
#define POPC(NAME, ARGS) \
  asm volatile("{ .reg .pred p; setp.ne.u32 p,%1,0; " NAME " %0,%2," ARGS "; }" \
               : "=r"(result) : "r"(p), "r"(id), "r"(n) : "memory")
#define FAMILY(BASE, NAME, ALIGN) \
      case BASE: asm volatile(NAME ".sync" ALIGN " %0;" : : "r"(id) : "memory"); break; \
      case BASE+1: asm volatile(NAME ".sync" ALIGN " %0,%1;" : : "r"(id), "r"(n) : "memory"); break; \
      case BASE+2: POPC(NAME ".red.popc" ALIGN ".u32", "p"); break; \
      case BASE+3: POPC(NAME ".red.popc" ALIGN ".u32", "%3,!p"); break; \
      case BASE+4: VOTE(NAME ".red.and" ALIGN ".pred", "p"); break; \
      case BASE+5: VOTE(NAME ".red.and" ALIGN ".pred", "%3,!p"); break; \
      case BASE+6: VOTE(NAME ".red.or" ALIGN ".pred", "p"); break; \
      case BASE+7: VOTE(NAME ".red.or" ALIGN ".pred", "%3,!p"); break
      switch (j) {
        FAMILY(0, "bar", "");
        FAMILY(8, "bar.cta", "");
        FAMILY(16, "barrier", "");
        FAMILY(24, "barrier.cta", "");
        FAMILY(32, "barrier", ".aligned");
        FAMILY(40, "barrier.cta", ".aligned");
      }
#undef FAMILY
#undef POPC
#undef VOTE
#endif
      dst.x[j][0] = result;
      dst.x[j][1] = scratch[source];
      __syncthreads();
    }
  }
}

#include "device.h"

int main() {
  U rows = 0;
  for (U n : sizes) rows += n * blocks * rounds;
  std::vector<Input> inputs(rows);
  std::vector<Output> outputs(rows);
  U seed = 0x79d56421u, offset = 0;
  for (U n : sizes) {
    for (U i = 0; i < n * blocks * rounds; ++i) {
      const U turn = i / n / blocks, kind = i / n % blocks, lane = i % n;
      const U target = (turn * 67 + 31) % n;
      seed = seed * 1664525u + 1013904223u;
      const U p = kind == 0 ? 0 : kind == 1 ? ~0u : kind == 2 ? lane == target : kind == 3 ? lane != target :
                  kind == 4 ? seed & 0x80000000u : kind == 5 ? lane % 2 == 0 : (seed >> 17) & 3u;
      inputs[offset+i] = {seed ^ i, p};
    }
    run(inputs.data() + offset, outputs.data() + offset, n * blocks * rounds, blocks, n);
    offset += n * blocks * rounds;
  }
#ifdef NATIVE
  save("native-barrier", inputs, outputs);
#else
  save("barrier", inputs, outputs);
#endif
}
