// SPDX-License-Identifier: Apache-2.0
// Runs of empty cp.async groups: each number of them from 0 to 7 between two copies and behind the second, with a wait for all but the last 0 to 8 groups. One file for nvcc and for the emulator.
//   DEEPER    the control: each wait leaves one group more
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
alignas(128) static thread_local unsigned char room[64 * 112 + 4096];
#endif

enum { RUN = 8, DEPTHS = 9, LANES = 64, BLOCKS = RUN * RUN * DEPTHS / LANES, SPELLINGS = 2, ROW = 28, LOOKS = 3 };
extern __shared__ __align__(16) unsigned char room[];
[[maybe_unused]] constexpr uint32_t kInFlight = 0xEEEEEEEEu;

template <int How>
__device__ inline void commit() {
  if constexpr (How == 0) asm volatile("cp.async.commit_group;" : : : "memory");
  else __pipeline_commit();
}
template <int How>
__device__ inline void issue(uint32_t* to, const uint32_t* from) {
  if constexpr (How == 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(uint32_t(__cvta_generic_to_shared(to))), "l"(from) : "memory");
  else __pipeline_memcpy_async(to, from, 16);
}
template <int How>
__device__ inline void wait(int depth) {
#ifdef DEEPER
  depth += depth < 8;
#endif
#define X(N)                                                                                   \
  if (depth == N) {                                                                            \
    if constexpr (How == 0) asm volatile("cp.async.wait_group " #N ";" : : : "memory");        \
    else __pipeline_wait_prior(N);                                                             \
  }
  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#undef X
  if (depth == 8) __pipeline_wait_prior(8);  // PTX has no such number
}

// The row of a lane: a guard, copy A, a guard, copy B, a guard, copy C and a guard, of 16 bytes each. C is issued before the wait and in no group yet.
template <int How>
__global__ void runs(const uint32_t* source, uint32_t* out) {
  const int t = threadIdx.x, me = blockIdx.x * LANES + t;
  const int between = me % RUN, behind = me / RUN % RUN, depth = me / (RUN * RUN);
  uint32_t* const row = (uint32_t*)room + ROW * t;
  for (int i = 0; i < ROW; ++i) row[i] = 0xC0000000u + (me << 8) + i;
  __syncthreads();
  issue<How>(row + 4, source + 12 * me);
  commit<How>();
  for (int i = 0; i < between; ++i) commit<How>();
  issue<How>(row + 12, source + 12 * me + 4);
  commit<How>();
  for (int i = 0; i < behind; ++i) commit<How>();
  issue<How>(row + 20, source + 12 * me + 8);
  wait<How>(depth);
  // By the lane itself, then by the one 33 places on, which sees through the block's barrier what this lane has waited for.
  const auto look = [&](int n, int of, bool all) {
    const int who = blockIdx.x * LANES + of;
    const bool a = all || who / (RUN * RUN) <= who % RUN + who / RUN % RUN + 1, b = all || who / (RUN * RUN) <= who / RUN % RUN;
    const volatile uint32_t* const from = (const uint32_t*)room + ROW * of;
    uint32_t* const to = out + (How * BLOCKS * LANES + me) * LOOKS * ROW + n * ROW;
    for (int i = 0; i < ROW; ++i) {
      const bool flies = i / 4 == 1 ? !a : i / 4 == 3 ? !b : i / 4 == 5 && !all;
#ifdef SETTLED
      to[i] = flies ? kInFlight : from[i];
#else
      (void)flies, to[i] = from[i];
#endif
    }
  };
  look(0, t, false);
  __syncthreads();
  look(1, (t + 33) % LANES, false);
  __syncthreads();
  commit<How>();
  if constexpr (How == 0) asm volatile("cp.async.wait_group 0;" : : : "memory");
  else __pipeline_wait_prior(0);
  __syncthreads();
  look(2, (t + 33) % LANES, true);
  __syncthreads();
}

int main() {
  constexpr size_t cases = BLOCKS * LANES, words = SPELLINGS * cases * LOOKS * ROW;
  static_assert(cases == RUN * RUN * DEPTHS);
  std::vector<uint4> source(3 * cases);
  for (size_t i = 0; i < 12 * cases; ++i) ((uint32_t*)source.data())[i] = uint32_t(i + 1) * 0x9E3779B1u;
  std::vector<uint32_t> host(words);
#ifdef CUDA_EMU_NVCC
  const uint32_t* const from = (const uint32_t*)source.data();
  uint32_t* const out = host.data();
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(from, 48 * cases);
  emu::register_global_memory(out, 4 * words);
#endif
  emu::run_grid(BLOCKS, LANES, LANES * 4 * ROW, [&] { runs<0>(from, out); });
  emu::run_grid(BLOCKS, LANES, LANES * 4 * ROW, [&] { runs<1>(from, out); });
#else
  uint32_t *from, *out;
  if (cudaMalloc(&from, 48 * cases) != cudaSuccess || cudaMalloc(&out, 4 * words) != cudaSuccess || cudaMemcpy(from, source.data(), 48 * cases, cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  runs<0><<<BLOCKS, LANES, LANES * 4 * ROW>>>(from, out);
  runs<1><<<BLOCKS, LANES, LANES * 4 * ROW>>>(from, out);
  if (cudaMemcpy(host.data(), out, 4 * words, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host.data(), 4, words, stdout);
  return fflush(stdout) != 0;
}
