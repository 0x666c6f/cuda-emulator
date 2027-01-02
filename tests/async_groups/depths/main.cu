// SPDX-License-Identifier: Apache-2.0
// Which copies are there after a wait for all but the last 0 to 8 groups. Each lane has ten groups of its own, some without a copy, and its own depth at each wait. One file for nvcc and for the emulator.
//   DEEPER    the control: each wait leaves one group more
//   SETTLED   bytes in flight are not looked at, as the race check stops at such a read
#include <cuda_pipeline.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#ifdef CUDA_EMU_NVCC
#include "ptx_traps.h"  // for tools/inline_ptx.py
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
alignas(128) static thread_local unsigned char room[32 * 656 + 4096];
#endif

enum { GROUPS = 10, COPIES = 2 * GROUPS, ROW = 164, LOOKS = GROUPS + 1, LANES = 32, BLOCKS = 48, SPELLINGS = 3, NONE = 9 };
extern __shared__ __align__(16) unsigned char room[];
constexpr uint32_t kInFlight = 0xEEEEEEEEu;

__host__ __device__ inline uint64_t some(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Copy k is in group k / 2, and has 16 bytes for itself between two guards of 16: bytes 32 k + 16 to 32 k + 31 of the lane's row. Of 4 or 8 bytes the others stay.
struct Copy { int bytes, at; };  // bytes 0: there is no such copy
__device__ inline Copy copy_of(uint64_t seed, int k) {
  const uint64_t r = some(seed * 64 + k);
  const int bytes = r % 7 == 0 ? 0 : 4 << (r >> 8) % 3;
  return {bytes, bytes ? int((r >> 16) % (16 / bytes)) * bytes : 0};
}
__device__ inline bool ahead(uint64_t seed, int g) { return some(seed * 64 + 32 + g) % 3 == 0; }     // the first copy of group g is issued before the wait behind group g - 1
__device__ inline int depth_of(uint64_t seed, int g) { return int(some(seed * 64 + 48 + g) % 10); }  // NONE: no wait

template <int How>
__device__ inline void issue(unsigned char* to, const unsigned char* from, int bytes) {
  if constexpr (How == 0) {
    const uint32_t near = uint32_t(__cvta_generic_to_shared(to));
    if (bytes == 4) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(near), "l"(from) : "memory");
    if (bytes == 8) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" : : "r"(near), "l"(from) : "memory");
    if (bytes == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(near), "l"(from) : "memory");
  } else {
    if (bytes == 4) __pipeline_memcpy_async(to, from, 4);
    if (bytes == 8) __pipeline_memcpy_async(to, from, 8);
    if (bytes == 16) __pipeline_memcpy_async(to, from, 16);
  }
}
#define EACH_DEPTH(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8)
template <int How>
__device__ inline void wait(nvcuda::experimental::pipeline& pipe, int g, int depth) {
#ifdef DEEPER
  depth += depth < 8;
#endif
  if constexpr (How == 0) {
#define X(N) if (depth == N) asm volatile("cp.async.wait_group " #N ";" : : : "memory");
    X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#undef X
    if (depth == 8) __pipeline_wait_prior(8);  // PTX has no such number
  } else if constexpr (How == 1) {
#define X(N) if (depth == N) __pipeline_wait_prior(N);
    EACH_DEPTH(X)
#undef X
  } else if (g % 2 && g + 1 >= depth) {
    pipe.wait(size_t(g + 1 - depth));  // it leaves the batch that it names in flight
  } else {
#define X(N) if (depth == N) pipe.wait_prior<N>();
    EACH_DEPTH(X)
#undef X
  }
}

template <int How>
__global__ void groups(const unsigned char* source, uint32_t* out) {
  const int t = threadIdx.x;
  const uint64_t me = uint64_t(How * BLOCKS + blockIdx.x) * LANES + t, seed = me + 1;
  uint32_t* const row = (uint32_t*)(room + t * 4 * ROW);
  const unsigned char* const from = source + me * 16 * COPIES;
  for (int i = 0; i < ROW; ++i) row[i] = uint32_t(some(seed << 20 | i));
  __syncthreads();
  nvcuda::experimental::pipeline pipe;
  const auto start = [&](int k) {
    const Copy c = copy_of(seed, k);
    issue<How>((unsigned char*)row + 32 * k + 16 + c.at, from + 16 * k + c.at, c.bytes);
  };
  int there = 0, issued = 0;  // groups that have to be there, and copies that were issued
  const auto look = [&](int n) {
    uint32_t* const to = out + (me * LOOKS + n) * ROW;
    for (int i = 0; i < ROW; ++i) {
      const int k = i / 8;
      bool flies = false;
      if (i % 8 >= 4 && k >= 2 * there && k < issued) {
        const Copy c = copy_of(seed, k);
        flies = 4 * (i % 8 - 4) >= c.at && 4 * (i % 8 - 4) < c.at + c.bytes;
      }
#ifdef SETTLED
      to[i] = flies ? kInFlight : ((volatile uint32_t*)row)[i];
#else
      to[i] = ((volatile uint32_t*)row)[i];
#endif
    }
  };
  for (int g = 0; g < GROUPS; ++g) {
    if (issued == 2 * g) start(2 * g);
    start(2 * g + 1);
    if constexpr (How == 2) pipe.commit();
    else if constexpr (How == 1) __pipeline_commit();
    else asm volatile("cp.async.commit_group;" : : : "memory");
    issued = 2 * g + 2;
    if (g + 1 < GROUPS && ahead(seed, g + 1)) start(issued++);
    const int depth = depth_of(seed, g);
    if (depth != NONE) {
      wait<How>(pipe, g, depth);
      if (g + 1 - depth > there) there = g + 1 - depth;
    }
    look(g);
  }
  there = GROUPS;
  if constexpr (How == 2) pipe.wait_prior<0>();
  else if constexpr (How == 1) __pipeline_wait_prior(0);
  else asm volatile("cp.async.wait_group 0;" : : : "memory");
  look(GROUPS);
}

int main() {
  constexpr size_t all = size_t(SPELLINGS) * BLOCKS * LANES, in = all * 16 * COPIES, words = all * LOOKS * ROW;
  std::vector<uint64_t> source(in / 8);
  for (size_t i = 0; i < source.size(); ++i) source[i] = some(~uint64_t(i));
  std::vector<uint32_t> host(words);
#ifdef CUDA_EMU_NVCC
  std::vector<unsigned __int128> copy(in / 16);
  memcpy(copy.data(), source.data(), in);
  const unsigned char* const from = (const unsigned char*)copy.data();
  uint32_t* const out = host.data();
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(copy.data(), in);
  emu::register_global_memory(out, 4 * words);
#endif
  emu::run_grid(BLOCKS, LANES, LANES * 4 * ROW, [&] { groups<0>(from, out); });
  emu::run_grid(BLOCKS, LANES, LANES * 4 * ROW, [&] { groups<1>(from, out); });
  emu::run_grid(BLOCKS, LANES, LANES * 4 * ROW, [&] { groups<2>(from, out); });
#else
  unsigned char* from;
  uint32_t* out;
  if (cudaMalloc(&from, in) != cudaSuccess || cudaMalloc(&out, 4 * words) != cudaSuccess || cudaMemcpy(from, source.data(), in, cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  groups<0><<<BLOCKS, LANES, LANES * 4 * ROW>>>(from, out);
  groups<1><<<BLOCKS, LANES, LANES * 4 * ROW>>>(from, out);
  groups<2><<<BLOCKS, LANES, LANES * 4 * ROW>>>(from, out);
  if (cudaMemcpy(host.data(), out, 4 * words, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host.data(), 4, words, stdout);
  return fflush(stdout) != 0;
}
