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
using S = __int128;
constexpr U threads = 128, cases = 44, rows = 1u << 14;
struct Input { Q initial, compare, a, b, c, other; };
struct Output { Q words[cases][7]; Q scratch[3]; };
static_assert(alignof(Q) == 16 && sizeof(Input) == 96 && sizeof(Output) == 4976);

__device__ static void start(Q* p, Q initial) {
  p[-1] = initial ^ Q(0x71a5194c02a655efull);
  *p = initial;
  p[1] = ~initial;
}
__device__ static void finish(const Q* p, Q* o) {
  o[4] = *p;
  o[5] = p[-1];
  o[6] = p[1];
}

__global__ void sweep(const Input* in, Output* out) {
  extern __shared__ __align__(128) Q storage[];
  const U thread = threadIdx.x, i = blockIdx.x * blockDim.x + thread;
  Q* s = storage + thread * 3 + 1;
  Q* g = out[i].scratch + 1;
  Q value = in[i].initial, compare = in[i].compare;
  Q a = in[i].a, b = in[i].b, c = in[i].c, other = in[i].other;
#ifndef NATIVE
  L lo, hi;
#endif
  for (U which = 0; which < cases; ++which) {
    Q* o = out[i].words[which];
    switch (which) {
#include "updates.inc"
    }
  }
}

#ifndef __CUDACC__
alignas(128) thread_local Q storage[8192];
#endif
#include "device.h"

static Q random_bits(U& state) {
  Q word = 0;
  for (int j = 0; j < 4; ++j) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    word = (word << 32) | state;
  }
  return word;
}
int main() {
  std::vector<Input> inputs(rows);
  std::vector<Output> outputs(rows);
  U seed = 0x7d8812ab;
  for (U i = 0; i < rows; ++i) {
    auto& x = inputs[i];
    x.initial = random_bits(seed);
    x.a = random_bits(seed);
    x.b = random_bits(seed);
    x.c = random_bits(seed);
    if (i < 128) x.initial = Q(1) << i;
    else if (i < 256) x.initial = ~(Q(1) << (i-128));
    else if (i < 512) x.initial = i & 1 ? ~Q(0) : 0;
    else if (i < 1024) x.initial = (Q(0xfff0000000000001ull) << 64) | 0x7ff8000000000055ull;
    if (i % 19 == 0) x.a = x.initial;
    if (i % 29 == 0) x.b = x.c;
    const Q bit = Q(1) << ((i / 4) % 64);
    x.compare = x.initial ^ (i & 1 ? bit : Q(0)) ^ (i & 2 ? bit << 64 : Q(0));
    const Q flip = Q(1) << ((i / 5) % 128);
    x.other = x.c ^ (i % 5 == 0 ? Q(0) : flip);
  }
  run(inputs.data(), outputs.data(), rows, rows / threads, threads, threads * 3 * sizeof(Q));
#ifdef NATIVE
  save("native", inputs, outputs);
#else
  save("atomic", inputs, outputs);
#endif
}
