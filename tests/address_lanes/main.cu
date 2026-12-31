// SPDX-License-Identifier: Apache-2.0
// In which memory an address is, asked by another lane than the one that has the object, in one file for nvcc and for the emulator. The words go to stdout, and none is an address.
// With WRONG_SPACE the object of each lane is in shared and not in local memory: the control.
#include <stdint.h>
#include <stdio.h>
#include <vector>
#ifdef CUDA_EMU_NVCC
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
extern thread_local unsigned char of_the_launch[];
#endif

enum { THREADS = 96, BYTES = 40, LAUNCH = 256, KINDS = 6, AWAY = 6, WORDS = 3 };
enum { LOCAL, VARIABLE, DYNAMIC, GLOBAL, PLAIN, GRID };  // where the object is that a lane hands over
struct Given { short s[7]; };

extern __shared__ __align__(16) unsigned char of_the_launch[];

// Not inline, so that no compiler knows where the address comes from.
__device__ __noinline__ uint32_t flags(const void* p) { return __isGlobal(p) | __isShared(p) << 4 | __isLocal(p) << 8 | __isConstant(p) << 12 | __isGridConstant(p) << 16; }

// Each lane hands over the start, its place and the end of one object of each kind. All others read the pointers behind a barrier, and never what is there.
__global__ void handed(uint32_t* out, unsigned char* global, const Given plain, const __grid_constant__ Given grid, uint32_t* own_out) {
  __shared__ const unsigned char* table[THREADS][KINDS][3];
  __shared__ unsigned char variable[THREADS];
  const int t = threadIdx.x, n = blockDim.x;
#ifdef WRONG_SPACE
  __shared__ unsigned char rows[THREADS][BYTES];
  unsigned char* const own = rows[t];
#else
  unsigned char own[BYTES];
#endif
  for (int i = 0; i < BYTES; ++i) ((volatile unsigned char*)own)[i] = (unsigned char)(t * 3 + i);
  const auto give = [&](int kind, const void* start, int at, int bytes) {
    const unsigned char* const p = (const unsigned char*)start;
    table[t][kind][0] = p, table[t][kind][1] = p + at, table[t][kind][2] = p + bytes;
  };
  give(LOCAL, own, t % BYTES, BYTES);
  give(VARIABLE, variable, t, THREADS);
  give(DYNAMIC, of_the_launch, t, LAUNCH);
  give(GLOBAL, global, t, THREADS);
  give(PLAIN, &plain, t % sizeof plain, sizeof plain);
  give(GRID, &grid, t % sizeof grid, sizeof grid);
  __syncthreads();
  constexpr int away[AWAY] = {0, 1, 31, 32, 63, 95};  // 0 is the lane itself
  for (int a = 0; a < AWAY; ++a)
    for (int kind = 0; kind < KINDS; ++kind) {
      const unsigned char* const volatile* const row = table[(t + away[a]) % n][kind];
      const unsigned char *const start = row[0], *const p = row[1], *const end = row[2];
      uint32_t* const o = out + ((t * AWAY + a) * KINDS + kind) * WORDS;
      o[0] = flags(p);
      o[1] = uint32_t(p - start) | uint32_t(end - p) << 16;
      o[2] = __isGridConstant(p) ? uint32_t(__cvta_generic_to_grid_constant(p) - __cvta_generic_to_grid_constant(start))
             : __isShared(p) ? uint32_t(__cvta_generic_to_shared(p)) - uint32_t(__cvta_generic_to_shared(start)) : 0;
    }
  // The lane itself: the number of its place, the way back and the byte there.
  uint32_t* const o = own_out + t * 3;
  const unsigned char* const mine = own + t % BYTES;
#ifdef WRONG_SPACE
  const size_t at = __cvta_generic_to_shared(mine), first = __cvta_generic_to_shared(own);
  const void* const back = __cvta_shared_to_generic(at);
#else
  const size_t at = __cvta_generic_to_local(mine), first = __cvta_generic_to_local(own);
  const void* const back = __cvta_local_to_generic(at);
#endif
  o[0] = uint32_t(at - first), o[1] = back == mine, o[2] = *(const volatile unsigned char*)back;
  __syncthreads();  // no lane ends while its variables are asked about
}

int main() {
  constexpr size_t words = THREADS * AWAY * KINDS * WORDS, all = words + THREADS * 3;
  std::vector<uint32_t> host(all);
  const Given given = {{1, 2, 3, 4, 5, 6, 7}};
#ifdef CUDA_EMU_NVCC
  std::vector<unsigned char> global(THREADS);
  uint32_t* const out = host.data();
  emu::shared_region(of_the_launch, 8192);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(out, 4 * all);
#endif
  emu::run_grid(1, THREADS, LAUNCH, [&] { handed(out, global.data(), given, given, out + words); });
#else
  uint32_t* out;
  unsigned char* global;
  if (cudaMalloc(&out, 4 * all) != cudaSuccess || cudaMalloc(&global, THREADS) != cudaSuccess) return 3;
  handed<<<1, THREADS, LAUNCH>>>(out, global, given, given, out + words);
  if (cudaMemcpy(host.data(), out, 4 * all, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host.data(), 4, all, stdout);
  return fflush(stdout) != 0;
}
