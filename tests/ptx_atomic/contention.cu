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
using L = unsigned long long;
using Q = unsigned __int128;
constexpr U threads = 128, groups = 6 * 256;
struct Input { Q initial, change, tag[threads]; };
struct Output { Q old[threads], previous[threads], after, final_word, scratch; };
static_assert(sizeof(Input) == 2080 && sizeof(Output) == 4144);

// Each block contests one cell. Each lane does a CAS with the same compare
// and replacement, then exchanges a unique 128-bit tag. The checker verifies
// all possible serial orders without predicting which lane wins.
__global__ void sweep(const Input* in, Output* out) {
  extern __shared__ __align__(128) Q storage[];
  const U thread = threadIdx.x, i = blockIdx.x;
  Q* p = i % 2 ? storage : &out[i].scratch;
  const Q original = in[i].initial, update = in[i].change, value = in[i].tag[thread];
  if (!thread) *p = original;
  __syncthreads();
  Q old;
#define CLAIM(scope) \
  asm volatile("atom.relaxed." scope ".cas.b128 %0,[%1],%2,%3;" \
               : "=q"(old) : "l"(p), "q"(original), "q"(update) : "memory")
  switch (i / 2 % 3) {
    case 0: CLAIM("cta"); break;
    case 1: CLAIM("gpu"); break;
    default: CLAIM("sys"); break;
  }
#undef CLAIM
  out[i].old[thread] = old;
  __syncthreads();
  if (!thread) out[i].after = *p;
  __syncthreads();
#define EXCHANGE(scope) \
  asm volatile("atom.relaxed." scope ".exch.b128 %0,[%1],%2;" \
               : "=q"(old) : "l"(p), "q"(value) : "memory")
  switch (i / 2 % 3) {
    case 0: EXCHANGE("cta"); break;
    case 1: EXCHANGE("gpu"); break;
    default: EXCHANGE("sys"); break;
  }
#undef EXCHANGE
  out[i].previous[thread] = old;
  __syncthreads();
  if (!thread) out[i].final_word = *p;
}

#ifndef __CUDACC__
alignas(128) thread_local Q storage[8192];
#endif
#include "device.h"

static Q word(U id, U group) {
  const L key = (L(id) << 32) | group;
  const L lo = key ^ ((L(group) * 0x209d793bdc455977ull) ^ 0xad12e80040000000ull);
  const L hi = ~(key * 0xbd81cc6ffd3473bdull);
  return (Q(hi) << 64) | lo;
}

int main() {
  std::vector<Input> inputs(groups);
  std::vector<Output> outputs(groups);
  for (U i = 0; i < groups; ++i) {
    inputs[i].initial = word(0, i);
    inputs[i].change = word(1, i);
    for (U j = 0; j < threads; ++j) inputs[i].tag[j] = word(2 + j, i);
  }
  run(inputs.data(), outputs.data(), groups, groups, threads, sizeof(Q));
  save("history", inputs, outputs);
}
