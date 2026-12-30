// SPDX-License-Identifier: Apache-2.0
// Operands that ptxas takes and few kernels have: factors and rows in FP32 registers, constants for C, and shared memory by an address of 64 bits, whose upper half has
// something else in every second case. The same source runs on a GB10 with nvcc and through tools/inline_ptx.py.   operands OUT
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define TILES __shared__ __align__(16) unsigned char tiles[2048];
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
alignas(64) static unsigned char tiles[1 << 14];
#define TILES
#endif

typedef uint32_t U;
constexpr U kCases = 4096, kWords = 40;
struct Lane {
  U in[12], out[kWords];
};
#define FLOATS(X, N) "f"(X[N]), "f"(X[N + 1]), "f"(X[N + 2]), "f"(X[N + 3])

__global__ void operands(Lane* all) {
  TILES
  Lane& mine = all[blockIdx.x * 32 + threadIdx.x];
  const U lane = threadIdx.x;
  float x[12], f[4], g[4];
  U r[4], n[4];
  memcpy(x, mine.in, sizeof x);
  U* out = mine.out;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0f00000000,0f80000000,0f3F800000,0fBF000000};"
               : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : FLOATS(x, 0), "f"(x[4]), "f"(x[5]));
  asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e3m2.e2m1.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=f"(g[0]), "=f"(g[1]), "=f"(g[2]), "=f"(g[3]) : FLOATS(x, 0), "f"(x[4]), "f"(x[5]), FLOATS(f, 0));
  memcpy(out, f, 16), memcpy(out + 4, g, 16);
  asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1;"
               : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : FLOATS(x, 0), FLOATS(x, 4), FLOATS(x, 8), "r"(lane % 2 ? 0x8C9DE4E4u : 0xEDC98484u));
  memcpy(out + 8, f, 16);
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=r"(n[0]), "=r"(n[1]), "=r"(n[2]), "=r"(n[3]) : FLOATS(x, 0), "f"(x[4]), "f"(x[5]), "r"(lane), "r"(7u), "r"(0u), "r"(~lane));
  asm volatile("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "f"(x[0]), "f"(x[1]), "f"(x[4]), "r"(n[0]), "r"(n[1]), "r"(n[2]), "r"(n[3]));
  memcpy(out + 12, n, 16), memcpy(out + 16, r, 16);
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=f"(f[0]) : "f"(x[6]));
  memcpy(out + 20, f, 4), out[21] = 0;

  const U low = (U)__cvta_generic_to_shared(tiles + lane * 16);
  const unsigned long long high = blockIdx.x % 2 ? (unsigned long long)(mine.in[11] | 1u) << 32 : 0;
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" : : "l"(high | low), FLOATS(x, 0) : "memory");
  asm volatile("stmatrix.sync.aligned.m16n8.x4.trans.shared::cta.b8 [%0+512], {%1,%2,%3,%4};" : : "l"(high | low), FLOATS(x, 4) : "memory");
  __syncwarp();
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(high | low) : "memory");
  asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4+512];" : "=f"(g[0]), "=f"(g[1]), "=f"(g[2]), "=f"(g[3]) : "l"(high | low) : "memory");
  memcpy(out + 22, f, 16), memcpy(out + 26, g, 16);
  for (U i = 0; i < 10; i++) out[30 + i] = i < 8 ? ((const U*)tiles)[lane + 32 * i] : 0;
}

int main(int argc, char** argv) {
  Lane* lanes;
#ifdef __CUDACC__
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) || !std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  if (cudaMallocHost(&lanes, 32 * kCases * sizeof *lanes)) return 5;
#else
  emu::shared_region(tiles, sizeof tiles);
  lanes = (Lane*)std::calloc(32 * kCases, sizeof *lanes);
#endif
  uint64_t s = 0;
  for (U l = 0; l < 32 * kCases; l++)
    for (U& w : lanes[l].in) {
      uint64_t z = s += 0x9E3779B97F4A7C15ull;
      z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull, z = (z ^ z >> 27) * 0x94D049BB133111EBull;
      w = (U)(z ^ z >> 31);
      if (l / 32 % 4 == 2) w &= 0xBCFFBCFFu;  // small enough for sums that end
      if (l / 32 % 4 == 3) w &= 0xBFBFBFBFu;
    }
#ifdef __CUDACC__
  operands<<<kCases, 32>>>(lanes);
  if (cudaGetLastError() || cudaDeviceSynchronize()) return 3;
#else
  emu::run_grid({kCases, 1, 1}, {32, 1, 1}, 2048, [&] { operands(lanes); });
#endif
  FILE* file = argc > 1 ? std::fopen(argv[1], "wb") : nullptr;
  if (!file) return 2;
  for (U l = 0; l < 32 * kCases; l++) std::fwrite(lanes[l].out, 4, kWords, file);
  return std::fclose(file) ? 6 : 0;
}
