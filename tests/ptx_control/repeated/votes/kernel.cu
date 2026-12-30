// SPDX-License-Identifier: Apache-2.0
// bar.red.and.pred and bar.red.or.pred as inline PTX in a loop, with no other barrier between two of them: 40 answers at one place in the source, true and false in turn. One source for nvcc and for the emulator.
#include <cstdint>
#include <cstdio>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif
constexpr uint32_t kSizes[] = {32, 64, 96, 256, 1024}, kBlocks = 10, kTurns = 40, kWords = 2;  // the answer and a guard
struct Votes { uint32_t yes[kTurns][32]; };                                                   // a bit for each thread

__global__ void answers(const Votes* votes, uint32_t* out) {
  const uint32_t t = threadIdx.x, n = blockDim.x, b = blockIdx.x;
  for (uint32_t turn = 0; turn < kTurns; ++turn) {
    const uint32_t p = votes[b].yes[turn][t / 32] >> t % 32 & 1u, id = (turn * 5 + b) % 16;
    uint32_t got;
#ifdef WRONG_OPERATOR  // the control: or where the case says and, and the reverse
#define AND "or"
#define OR "and"
#else
#define AND "and"
#define OR "or"
#endif
#define VOTE(NAME, ARGS) asm volatile("{ .reg .pred p; .reg .pred v; setp.ne.u32 p,%1,0; " NAME " v," ARGS "; selp.u32 %0,1,0,v; }" : "=r"(got) : "r"(p), "r"(id), "r"(n) : "memory")
    switch (b % 5) {
      case 0: VOTE("bar.red." AND ".pred", "%2,p"); break;
      case 1: VOTE("bar.red." AND ".pred", "%2,%3,!p"); break;
      case 2: VOTE("barrier.cta.red." AND ".aligned.pred", "0,p"); break;
      case 3: VOTE("bar.red." OR ".pred", "%2,p"); break;
      default: VOTE("bar.red." OR ".pred", "%2,%3,!p");
    }
    uint32_t* const to = out + ((b * kTurns + turn) * n + t) * kWords;
    to[0] = got;
  }
}

int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  for (uint32_t n : kSizes) {
    std::vector<Votes> votes(kBlocks);
    if (fread(votes.data(), sizeof(Votes), kBlocks, f) != kBlocks) return 2;
    std::vector<uint32_t> out(size_t(kBlocks) * kTurns * n * kWords, 0xDEADBEEFu);
#ifdef __CUDACC__
    Votes* a;
    uint32_t* b;
    if (cudaMalloc(&a, kBlocks * sizeof(Votes)) || cudaMalloc(&b, out.size() * 4) || cudaMemcpy(a, votes.data(), kBlocks * sizeof(Votes), cudaMemcpyHostToDevice) || cudaMemcpy(b, out.data(), out.size() * 4, cudaMemcpyHostToDevice)) return 3;
    answers<<<kBlocks, n>>>(a, b);
    if (cudaGetLastError() || cudaMemcpy(out.data(), b, out.size() * 4, cudaMemcpyDeviceToHost)) return 4;
#else
    alignas(128) static uint8_t region[8192];
    emu::shared_region(region, sizeof region);
    emu::run_grid(kBlocks, n, 0, [&] { answers(votes.data(), out.data()); });
#endif
    if (fwrite(out.data(), 4, out.size(), stdout) != out.size()) return 5;
  }
}
