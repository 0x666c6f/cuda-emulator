// SPDX-License-Identifier: Apache-2.0
// cp.async.wait_group with numbers to 63 and beyond, and __pipeline_wait_prior with any: 72 groups of a lane, most of them empty, a wait, up to five more groups and a second wait. One file for nvcc and for the emulator.
//   DEEPER    the control: each wait for all but the last N < 63 leaves one group more
//   SETTLED   bytes in flight are not looked at, as the race check stops at such a read
#include <cuda_pipeline.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#ifdef CUDA_EMU_NVCC
#include "ptx_traps.h"  // for tools/inline_ptx.py
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
alignas(128) static thread_local unsigned char room[64 * 336 + 4096];
#endif

enum { LANES = 64, SLOTS = 10, ROW = 4 + 8 * SLOTS, LOOKS = 4, FIRST = 72 };
struct Case { int depth[2], left[2], group[SLOTS], more; };  // the number of each wait, how many groups that leaves, the group of each copy or -1, the groups behind the first wait
extern __shared__ __align__(16) unsigned char room[];

#ifdef DEEPER
#define NEXT(N) (N < 0 || N > 62 ? N : N + 1)
#else
#define NEXT(N) N
#endif
template <int N>
__device__ inline void ptx_wait() { asm volatile("cp.async.wait_group %0;" : : "n"(NEXT(N)) : "memory"); }
template <int How>
__device__ inline void wait(int depth) {
  if constexpr (How == 1) return __pipeline_wait_prior(size_t((long long)NEXT(depth)));
#define X(N) if (depth == N) ptx_wait<N>();
  X(0) X(1) X(7) X(8) X(9) X(15) X(16) X(31) X(32) X(33) X(62) X(63) X(64) X(65) X(1000) X(-1)
#undef X
}

template <int How>
__global__ void deep(const Case* cases, const uint32_t* source, uint32_t* out) {
  const int t = threadIdx.x, me = blockIdx.x * LANES + t;
  const Case c = cases[me];
  uint32_t* const row = (uint32_t*)room + ROW * t;
  for (int i = 0; i < ROW; ++i) row[i] = 0xC0000000u + (me << 8) + i;
  __syncthreads();
  const auto groups = [&](int from, int to) {
    for (int g = from; g < to; ++g) {
      for (int s = 0; s < SLOTS; ++s)
        if (c.group[s] == g) __pipeline_memcpy_async(row + 4 + 8 * s, source + 4 * (SLOTS * me + s), 16);
      if constexpr (How == 0) asm volatile("cp.async.commit_group;" : : : "memory");
      else __pipeline_commit();
    }
  };
  const auto look = [&](int n, int of) {
    const Case d = cases[blockIdx.x * LANES + of];
    const volatile uint32_t* const from = (const uint32_t*)room + ROW * of;
    for (int i = 0; i < ROW; ++i) {
      bool flies = false;
#ifdef SETTLED
      const int g = i % 8 >= 4 && i / 8 < SLOTS ? d.group[i / 8] : -1;
      flies = g >= 0 && n < 3 && (n == 0 ? g < FIRST && g + d.left[0] >= FIRST : (g >= FIRST || g + d.left[0] >= FIRST) && g + d.left[1] >= FIRST + d.more);
#endif
      out[(How * int(gridDim.x) * LANES + me) * LOOKS * ROW + n * ROW + i] = flies ? 0xEEEEEEEEu : from[i];
    }
  };
  groups(0, FIRST);
  wait<How>(c.depth[0]);
  look(0, t);
  groups(FIRST, FIRST + c.more);
  wait<How>(c.depth[1]);
  look(1, t);
  __syncthreads();
  look(2, (t + 33) % LANES);  // another lane of the other warp, through the block's barrier
  __syncthreads();
  __pipeline_wait_prior(0);
  __syncthreads();
  look(3, (t + 33) % LANES);
  __syncthreads();
}

int main(int argc, char** argv) {
  std::vector<Case> cases;
  FILE* const f = argc > 1 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  for (Case c; fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  const size_t half = cases.size() / 2, words = 2 * half * LOOKS * ROW, copied = 2 * half * SLOTS;
  const int blocks = int(half / LANES);
  std::vector<uint4> source(copied);
  for (size_t i = 0; i < 4 * copied; ++i) ((uint32_t*)source.data())[i] = uint32_t(i + 1) * 0x9E3779B1u;
  std::vector<uint32_t> host(words);
#ifdef CUDA_EMU_NVCC
  const Case* const plan = cases.data();
  const uint32_t* const from = (const uint32_t*)source.data();
  uint32_t* const out = host.data();
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(plan, cases.size() * sizeof(Case));
  emu::register_global_memory(from, 16 * copied);
  emu::register_global_memory(out, 4 * words);
#endif
  emu::run_grid(blocks, LANES, LANES * 4 * ROW, [&] { deep<0>(plan, from, out); });
  emu::run_grid(blocks, LANES, LANES * 4 * ROW, [&] { deep<1>(plan + half, from + 4 * SLOTS * half, out); });
#else
  Case* plan; uint32_t *from, *out;
  if (cudaMalloc(&plan, cases.size() * sizeof(Case)) || cudaMalloc(&from, 16 * copied) || cudaMalloc(&out, 4 * words)) return 3;
  if (cudaMemcpy(plan, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice) || cudaMemcpy(from, source.data(), 16 * copied, cudaMemcpyHostToDevice)) return 3;
  deep<0><<<blocks, LANES, LANES * 4 * ROW>>>(plan, from, out);
  deep<1><<<blocks, LANES, LANES * 4 * ROW>>>(plan + half, from + 4 * SLOTS * half, out);
  if (cudaMemcpy(host.data(), out, 4 * words, cudaMemcpyDeviceToHost)) return 4;
#endif
  fwrite(host.data(), 4, words, stdout);
  return fflush(stdout) != 0;
}
