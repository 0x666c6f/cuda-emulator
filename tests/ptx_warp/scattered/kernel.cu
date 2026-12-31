// SPDX-License-Identifier: Apache-2.0
// shfl.sync.{idx,up,down,bfly}.b32 as inline PTX, over scattered lanes of a warp, with a segment mask and a bound of its own. One source for nvcc and for the emulator.
#include <cstdint>
#include <cstdio>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif
struct Case { uint32_t word[32], mask[32], selector[32], way, bound, wrong, spare; };  // mask 0: a lane that does not call. wrong: a bound with another segment, with which each lane still reads one that calls
constexpr uint32_t kLanes = 32, kWords = 3;                                               // the word, the predicate and a guard

__global__ void shuffles(const Case* cases, uint32_t* out) {
  const uint32_t lane = threadIdx.x;
  const Case& me = cases[blockIdx.x];
  uint32_t* const to = out + (blockIdx.x * kLanes + lane) * kWords;
  const uint32_t a = me.word[lane], b = me.selector[lane], m = me.mask[lane];
#ifdef WRONG_SEGMENT
  const uint32_t c = me.wrong;
#else
  const uint32_t c = me.bound;
#endif
  uint32_t d = 0, p = 0;
#define SH(MODE) asm volatile("{ .reg .pred p; shfl.sync." MODE ".b32 %0|p, %2, %3, %4, %5; selp.u32 %1, 1, 0, p; }" : "=r"(d), "=r"(p) : "r"(a), "r"(b), "r"(c), "r"(m))
  if (m) {
    if (me.way == 0) SH("idx");
    if (me.way == 1) SH("up");
    if (me.way == 2) SH("down");
    if (me.way == 3) SH("bfly");
    to[0] = d;
    to[1] = p;
  }
  asm volatile("bar.warp.sync 0xffffffff;");  // the lanes that do not call wait here, so they are still there while the others shuffle
}

int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  std::vector<Case> cases;
  for (Case c; fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  const uint32_t n = uint32_t(cases.size());
  std::vector<uint32_t> out(size_t(n) * kLanes * kWords, 0xDEADBEEFu);
#ifdef __CUDACC__
  Case* a;
  uint32_t* b;
  if (cudaMalloc(&a, n * sizeof(Case)) || cudaMalloc(&b, out.size() * 4) || cudaMemcpy(a, cases.data(), n * sizeof(Case), cudaMemcpyHostToDevice) || cudaMemcpy(b, out.data(), out.size() * 4, cudaMemcpyHostToDevice)) return 3;
  shuffles<<<n, kLanes>>>(a, b);
  if (cudaGetLastError() || cudaMemcpy(out.data(), b, out.size() * 4, cudaMemcpyDeviceToHost)) return 4;
#else
  alignas(128) static uint8_t region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(n, kLanes, 0, [&] { shuffles(cases.data(), out.data()); });
#endif
  return fwrite(out.data(), 4, out.size(), stdout) != out.size();
}
