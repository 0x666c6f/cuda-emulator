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
constexpr U threads = 32, cases = 64, rows = 4096;
struct alignas(16) Input { U x[12]; };
struct Output { U x[cases][24]; U policy[4]; };
static_assert(sizeof(Input) == 48 && sizeof(Output) == 6160 && rows % threads == 0);

__global__ void sweep(const Input* in, Output* out) {
  extern __shared__ __align__(128) U storage[];
  const U thread = threadIdx.x, i = blockIdx.x * blockDim.x + thread;
  U* ptr = storage + thread * 24;
  const U* src = in[i].x;
  const U addr = U(__cvta_generic_to_shared(ptr)), ignore = (i / 2) % 2 ? 0x80000000u : 0u;
  L first, last;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(first));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;" : "=l"(last));
  const L policy = (i & 1) ? first : last;
  out[i].policy[0] = U(policy);
  out[i].policy[1] = U(policy >> 32);
  const U* associated = src;
#ifdef NATIVE
  associated = static_cast<const U*>(__nv_associate_access_property(src, policy));
  out[i].policy[3] = associated[0];
#else
  asm volatile("ld.global.L2::cache_hint.b32 %0,[%1],%2;"
               : "=r"(out[i].policy[3]) : "l"(associated), "l"(policy) : "memory");
#endif
  out[i].policy[2] = associated == src;
  for (U which = 0; which < cases; ++which) {
    U* dst = out[i].x[which];
    for (U j = 0; j < 24; ++j) ptr[j] = 0xca000000u ^ (which << 14) ^ (j << 8) ^ i;
    switch (which) {
#include "schedule.inc"
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    for (U j = 8; j < 24; ++j) dst[j] = ptr[j];
  }
}

#ifndef __CUDACC__
alignas(128) thread_local U storage[32768];
#define COPY_STORAGE
#endif
#include "device.h"

int main() {
  std::vector<Input> inputs(rows);
  std::vector<Output> outputs(rows);
  U seed = 0x10944fe2;
  for (U i = 0; i < rows; ++i) {
    for (U& v : inputs[i].x) {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      v = seed | 0x01010101u;
    }
  }
  run(inputs.data(), outputs.data(), rows, rows / threads, threads, threads * 24 * 4);
#ifdef NATIVE
  save("native-copy", inputs, outputs);
#else
  save("copy", inputs, outputs);
#endif
}
