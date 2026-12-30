// SPDX-License-Identifier: Apache-2.0
// Bit-exact GB10 vs CPU emulator replay for all 102 sm_121a PTX ISA 9.5 Section 9.7.9 integer-to-integer cvt[.sat] forms.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EMU_HD __host__ __device__
#define EMU_DEV __device__
#else
#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "ptx_traps.h"
#define EMU_HD
#define EMU_DEV
#endif

namespace {

constexpr int N = 512;

struct CaseOut {
  uint16_t r16[28];
  uint32_t r32[54];
  uint64_t r64[21];
};

EMU_HD uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

EMU_DEV void eval_one(uint64_t in, CaseOut& out) {
  const uint16_t s_h = uint16_t(in);
  const uint32_t s_r = uint32_t(in);
  const uint64_t s_l = in;
  std::memset(&out, 0, sizeof(out));
  asm volatile("{ .reg .b8 s; .reg .b8 d; cvt.u8.u32 s, %1; cvt.u8.u8 d, s; cvt.u32.u8 %0, d; }" : "=r"(out.r32[0]) : "r"(s_r));
  asm volatile("{ .reg .b8 s; .reg .b8 d; cvt.u8.u32 s, %1; cvt.u8.s8 d, s; cvt.u32.u8 %0, d; }" : "=r"(out.r32[1]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[2]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.u8.s16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[3]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[4]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.s32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[5]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[6]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.s64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[7]) : "l"(s_l));
  asm volatile("{ .reg .b8 s; .reg .b8 d; cvt.u8.u32 s, %1; cvt.s8.u8 d, s; cvt.u32.u8 %0, d; }" : "=r"(out.r32[8]) : "r"(s_r));
  asm volatile("{ .reg .b8 s; .reg .b8 d; cvt.u8.u32 s, %1; cvt.s8.s8 d, s; cvt.u32.u8 %0, d; }" : "=r"(out.r32[9]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.s8.u16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[10]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.s8.s16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[11]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.s8.u32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[12]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.s8.s32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[13]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.s8.u64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[14]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.s8.s64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[15]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.u16.u8 %0, t; }" : "=h"(out.r16[0]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.u16.s8 %0, t; }" : "=h"(out.r16[1]) : "r"(s_r));
  asm volatile("cvt.u16.u16 %0, %1;" : "=h"(out.r16[2]) : "h"(s_h));
  asm volatile("cvt.u16.s16 %0, %1;" : "=h"(out.r16[3]) : "h"(s_h));
  asm volatile("cvt.u16.u32 %0, %1;" : "=h"(out.r16[4]) : "r"(s_r));
  asm volatile("cvt.u16.s32 %0, %1;" : "=h"(out.r16[5]) : "r"(s_r));
  asm volatile("cvt.u16.u64 %0, %1;" : "=h"(out.r16[6]) : "l"(s_l));
  asm volatile("cvt.u16.s64 %0, %1;" : "=h"(out.r16[7]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.s16.u8 %0, t; }" : "=h"(out.r16[8]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.s16.s8 %0, t; }" : "=h"(out.r16[9]) : "r"(s_r));
  asm volatile("cvt.s16.u16 %0, %1;" : "=h"(out.r16[10]) : "h"(s_h));
  asm volatile("cvt.s16.s16 %0, %1;" : "=h"(out.r16[11]) : "h"(s_h));
  asm volatile("cvt.s16.u32 %0, %1;" : "=h"(out.r16[12]) : "r"(s_r));
  asm volatile("cvt.s16.s32 %0, %1;" : "=h"(out.r16[13]) : "r"(s_r));
  asm volatile("cvt.s16.u64 %0, %1;" : "=h"(out.r16[14]) : "l"(s_l));
  asm volatile("cvt.s16.s64 %0, %1;" : "=h"(out.r16[15]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[16]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.u32.s8 %0, t; }" : "=r"(out.r32[17]) : "r"(s_r));
  asm volatile("cvt.u32.u16 %0, %1;" : "=r"(out.r32[18]) : "h"(s_h));
  asm volatile("cvt.u32.s16 %0, %1;" : "=r"(out.r32[19]) : "h"(s_h));
  asm volatile("cvt.u32.u32 %0, %1;" : "=r"(out.r32[20]) : "r"(s_r));
  asm volatile("cvt.u32.s32 %0, %1;" : "=r"(out.r32[21]) : "r"(s_r));
  asm volatile("cvt.u32.u64 %0, %1;" : "=r"(out.r32[22]) : "l"(s_l));
  asm volatile("cvt.u32.s64 %0, %1;" : "=r"(out.r32[23]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.s32.u8 %0, t; }" : "=r"(out.r32[24]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.s32.s8 %0, t; }" : "=r"(out.r32[25]) : "r"(s_r));
  asm volatile("cvt.s32.u16 %0, %1;" : "=r"(out.r32[26]) : "h"(s_h));
  asm volatile("cvt.s32.s16 %0, %1;" : "=r"(out.r32[27]) : "h"(s_h));
  asm volatile("cvt.s32.u32 %0, %1;" : "=r"(out.r32[28]) : "r"(s_r));
  asm volatile("cvt.s32.s32 %0, %1;" : "=r"(out.r32[29]) : "r"(s_r));
  asm volatile("cvt.s32.u64 %0, %1;" : "=r"(out.r32[30]) : "l"(s_l));
  asm volatile("cvt.s32.s64 %0, %1;" : "=r"(out.r32[31]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.u64.u8 %0, t; }" : "=l"(out.r64[0]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.u64.s8 %0, t; }" : "=l"(out.r64[1]) : "r"(s_r));
  asm volatile("cvt.u64.u16 %0, %1;" : "=l"(out.r64[2]) : "h"(s_h));
  asm volatile("cvt.u64.s16 %0, %1;" : "=l"(out.r64[3]) : "h"(s_h));
  asm volatile("cvt.u64.u32 %0, %1;" : "=l"(out.r64[4]) : "r"(s_r));
  asm volatile("cvt.u64.s32 %0, %1;" : "=l"(out.r64[5]) : "r"(s_r));
  asm volatile("cvt.u64.u64 %0, %1;" : "=l"(out.r64[6]) : "l"(s_l));
  asm volatile("cvt.u64.s64 %0, %1;" : "=l"(out.r64[7]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.s64.u8 %0, t; }" : "=l"(out.r64[8]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.s64.s8 %0, t; }" : "=l"(out.r64[9]) : "r"(s_r));
  asm volatile("cvt.s64.u16 %0, %1;" : "=l"(out.r64[10]) : "h"(s_h));
  asm volatile("cvt.s64.s16 %0, %1;" : "=l"(out.r64[11]) : "h"(s_h));
  asm volatile("cvt.s64.u32 %0, %1;" : "=l"(out.r64[12]) : "r"(s_r));
  asm volatile("cvt.s64.s32 %0, %1;" : "=l"(out.r64[13]) : "r"(s_r));
  asm volatile("cvt.s64.u64 %0, %1;" : "=l"(out.r64[14]) : "l"(s_l));
  asm volatile("cvt.s64.s64 %0, %1;" : "=l"(out.r64[15]) : "l"(s_l));
  asm volatile("{ .reg .b8 s; .reg .b8 d; cvt.u8.u32 s, %1; cvt.sat.u8.s8 d, s; cvt.u32.u8 %0, d; }" : "=r"(out.r32[32]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.sat.u8.u16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[33]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.sat.u8.s16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[34]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.sat.u8.u32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[35]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.sat.u8.s32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[36]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.sat.u8.u64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[37]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.sat.u8.s64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[38]) : "l"(s_l));
  asm volatile("{ .reg .b8 s; .reg .b8 d; cvt.u8.u32 s, %1; cvt.sat.s8.u8 d, s; cvt.u32.u8 %0, d; }" : "=r"(out.r32[39]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.sat.s8.u16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[40]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.sat.s8.s16 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[41]) : "h"(s_h));
  asm volatile("{ .reg .b8 t; cvt.sat.s8.u32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[42]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.sat.s8.s32 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[43]) : "r"(s_r));
  asm volatile("{ .reg .b8 t; cvt.sat.s8.u64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[44]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.sat.s8.s64 t, %1; cvt.u32.u8 %0, t; }" : "=r"(out.r32[45]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.sat.u16.s8 %0, t; }" : "=h"(out.r16[16]) : "r"(s_r));
  asm volatile("cvt.sat.u16.s16 %0, %1;" : "=h"(out.r16[17]) : "h"(s_h));
  asm volatile("cvt.sat.u16.u32 %0, %1;" : "=h"(out.r16[18]) : "r"(s_r));
  asm volatile("cvt.sat.u16.s32 %0, %1;" : "=h"(out.r16[19]) : "r"(s_r));
  asm volatile("cvt.sat.u16.u64 %0, %1;" : "=h"(out.r16[20]) : "l"(s_l));
  asm volatile("cvt.sat.u16.s64 %0, %1;" : "=h"(out.r16[21]) : "l"(s_l));
  asm volatile("cvt.sat.s16.u16 %0, %1;" : "=h"(out.r16[22]) : "h"(s_h));
  asm volatile("cvt.sat.s16.u32 %0, %1;" : "=h"(out.r16[23]) : "r"(s_r));
  asm volatile("cvt.sat.s16.s32 %0, %1;" : "=h"(out.r16[24]) : "r"(s_r));
  asm volatile("cvt.sat.s16.u64 %0, %1;" : "=h"(out.r16[25]) : "l"(s_l));
  asm volatile("cvt.sat.s16.s64 %0, %1;" : "=h"(out.r16[26]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.sat.u32.s8 %0, t; }" : "=r"(out.r32[46]) : "r"(s_r));
  asm volatile("cvt.sat.u32.s16 %0, %1;" : "=r"(out.r32[47]) : "h"(s_h));
  asm volatile("cvt.sat.u32.s32 %0, %1;" : "=r"(out.r32[48]) : "r"(s_r));
  asm volatile("cvt.sat.u32.u64 %0, %1;" : "=r"(out.r32[49]) : "l"(s_l));
  asm volatile("cvt.sat.u32.s64 %0, %1;" : "=r"(out.r32[50]) : "l"(s_l));
  asm volatile("cvt.sat.s32.u32 %0, %1;" : "=r"(out.r32[51]) : "r"(s_r));
  asm volatile("cvt.sat.s32.u64 %0, %1;" : "=r"(out.r32[52]) : "l"(s_l));
  asm volatile("cvt.sat.s32.s64 %0, %1;" : "=r"(out.r32[53]) : "l"(s_l));
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.sat.u64.s8 %0, t; }" : "=l"(out.r64[16]) : "r"(s_r));
  asm volatile("cvt.sat.u64.s16 %0, %1;" : "=l"(out.r64[17]) : "h"(s_h));
  asm volatile("cvt.sat.u64.s32 %0, %1;" : "=l"(out.r64[18]) : "r"(s_r));
  asm volatile("cvt.sat.u64.s64 %0, %1;" : "=l"(out.r64[19]) : "l"(s_l));
  asm volatile("cvt.sat.s64.u64 %0, %1;" : "=l"(out.r64[20]) : "l"(s_l));
}

#ifdef __CUDACC__
__global__ void eval_kernel(const uint64_t* in, CaseOut* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) eval_one(in[idx], out[idx]);
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;

#ifndef __CUDACC__
  alignas(128) static thread_local uint32_t shared_storage[4096];
  emu::shared_region(shared_storage, sizeof(shared_storage));
#endif

  const uint64_t edges[] = {
      0ULL, 1ULL, 2ULL, 0x7EULL, 0x7FULL, 0x80ULL, 0x81ULL, 0xFEULL, 0xFFULL,
      0x100ULL, 0x7FFEULL, 0x7FFFULL, 0x8000ULL, 0x8001ULL, 0xFFFEULL, 0xFFFFULL,
      0x10000ULL, 0x7FFFFFFEULL, 0x7FFFFFFFULL, 0x80000000ULL, 0x80000001ULL,
      0xFFFFFFFEULL, 0xFFFFFFFFULL, 0x100000000ULL,
      0x7FFFFFFFFFFFFFFEULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
      0x8000000000000001ULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL,
      0xFFFFFFFFFFFFFF80ULL, 0xFFFFFFFFFFFFFF7FULL, 0xFFFFFFFFFFFF8000ULL,
      0xFFFFFFFFFFFF7FFFULL, 0xFFFFFFFF80000000ULL, 0xFFFFFFFF7FFFFFFFULL,
  };
  constexpr int NE = int(sizeof(edges) / sizeof(edges[0]));

  std::vector<uint64_t> h_in(N);
  uint64_t rng = 0xabcdef0123456789ULL;
  int idx = 0;
  for (int i = 0; i < NE && idx < N; ++i) h_in[idx++] = edges[i];
  while (idx < N) h_in[idx++] = splitmix64(rng);

  std::vector<CaseOut> h_out(N);
  std::memset(h_out.data(), 0, h_out.size() * sizeof(CaseOut));

#ifdef __CUDACC__
  uint64_t* d_in = nullptr;
  CaseOut* d_out = nullptr;
  if (cudaMalloc(&d_in, N * sizeof(uint64_t)) != cudaSuccess ||
      cudaMalloc(&d_out, N * sizeof(CaseOut)) != cudaSuccess) return 3;
  cudaMemcpy(d_in, h_in.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice);
  eval_kernel<<<N / 32, 32>>>(d_in, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), d_out, N * sizeof(CaseOut), cudaMemcpyDeviceToHost);
  cudaFree(d_in);
  cudaFree(d_out);
#else
  emu::run_grid(dim3(N / 32), dim3(32), 0, [&]() {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (k < N) eval_one(h_in[k], h_out[k]);
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(CaseOut);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
