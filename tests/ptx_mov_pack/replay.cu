// SPDX-License-Identifier: Apache-2.0
// Bit-exact GB10 vs CPU emulator replay for all 26 sm_121a PTX ISA 9.5 Section 9.7.8 scalar mov & vector pack/unpack forms.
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
  uint16_t r16[12];
  uint32_t r32[18];
  uint64_t r64[14];
};

EMU_HD uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

EMU_DEV void eval_one(uint64_t in0, uint64_t in1, CaseOut& out) {
  std::memset(&out, 0, sizeof(out));
  const uint16_t h0 = uint16_t(in0), h1 = uint16_t(in0 >> 16), h2 = uint16_t(in0 >> 32), h3 = uint16_t(in0 >> 48);
  const uint32_t u0 = uint32_t(in0), u1 = uint32_t(in1);
  float f0 = 0.0f, f1 = 0.0f;
  double d0 = 0.0;
  std::memcpy(&f0, &u0, 4);
  std::memcpy(&f1, &u1, 4);
  std::memcpy(&d0, &in0, 8);

  // 1. All 12 scalar register-to-register mov forms + 4 bit-reinterpreting f<->r / d<->l forms
  asm volatile("{ .reg .pred p; .reg .pred q; setp.ne.u32 p, %1, 0; mov.pred q, p; selp.u32 %0, 1, 0, q; }"
               : "=r"(out.r32[0]) : "r"(u0 & 1u));
  asm volatile("mov.b16 %0, %1;" : "=h"(out.r16[0]) : "h"(h0));
  asm volatile("mov.u16 %0, %1;" : "=h"(out.r16[1]) : "h"(h1));
  asm volatile("mov.s16 %0, %1;" : "=h"(out.r16[2]) : "h"(h2));
  asm volatile("mov.b32 %0, %1;" : "=r"(out.r32[1]) : "r"(u0));
  asm volatile("mov.u32 %0, %1;" : "=r"(out.r32[2]) : "r"(u1));
  asm volatile("mov.s32 %0, %1;" : "=r"(out.r32[3]) : "r"(u0));
  float f_out = 0.0f;
  asm volatile("mov.f32 %0, %1;" : "=f"(f_out) : "f"(f0));
  std::memcpy(&out.r32[4], &f_out, 4);
  asm volatile("mov.b32 %0, %1;" : "=f"(f_out) : "r"(u1));
  std::memcpy(&out.r32[5], &f_out, 4);
  asm volatile("mov.b32 %0, %1;" : "=r"(out.r32[6]) : "f"(f1));

  asm volatile("mov.b64 %0, %1;" : "=l"(out.r64[0]) : "l"(in0));
  asm volatile("mov.u64 %0, %1;" : "=l"(out.r64[1]) : "l"(in1));
  asm volatile("mov.s64 %0, %1;" : "=l"(out.r64[2]) : "l"(in0));
  double d_out = 0.0;
  asm volatile("mov.f64 %0, %1;" : "=d"(d_out) : "d"(d0));
  std::memcpy(&out.r64[3], &d_out, 8);
  asm volatile("mov.b64 %0, %1;" : "=d"(d_out) : "l"(in1));
  std::memcpy(&out.r64[4], &d_out, 8);
  asm volatile("mov.b64 %0, %1;" : "=l"(out.r64[5]) : "d"(d0));

  // 2. mov.b16 pack/unpack {b8, b8} <-> b16
  asm volatile("{ .reg .b8 a; .reg .b8 b; cvt.u8.u32 a, %1; cvt.u8.u32 b, %2; mov.b16 %0, {a, b}; }"
               : "=h"(out.r16[3]) : "r"(u0), "r"(u1));
  asm volatile("{ .reg .b8 a; .reg .b8 b; mov.b16 {a, b}, %2; cvt.u32.u8 %0, a; cvt.u32.u8 %1, b; }"
               : "=r"(out.r32[7]), "=r"(out.r32[8]) : "h"(h3));

  // 3. mov.b32 pack/unpack {h, h} <-> r/f
  asm volatile("mov.b32 %0, {%1, %2};" : "=r"(out.r32[9]) : "h"(h0), "h"(h1));
  asm volatile("mov.b32 {%0, %1}, %2;" : "=h"(out.r16[4]), "=h"(out.r16[5]) : "r"(u1));
  asm volatile("mov.b32 %0, {%1, %2};" : "=f"(f_out) : "h"(h2), "h"(h3));
  std::memcpy(&out.r32[10], &f_out, 4);
  asm volatile("mov.b32 {%0, %1}, %2;" : "=h"(out.r16[6]), "=h"(out.r16[7]) : "f"(f0));

  // 4. mov.b64 pack/unpack {r, r} <-> l/d, {f, f} <-> l, {h, h, h, h} <-> l
  asm volatile("mov.b64 %0, {%1, %2};" : "=l"(out.r64[6]) : "r"(u0), "r"(u1));
  asm volatile("mov.b64 {%0, %1}, %2;" : "=r"(out.r32[11]), "=r"(out.r32[12]) : "l"(in1));
  asm volatile("mov.b64 %0, {%1, %2};" : "=l"(out.r64[7]) : "f"(f0), "f"(f1));
  float fu0 = 0.0f, fu1 = 0.0f;
  asm volatile("mov.b64 {%0, %1}, %2;" : "=f"(fu0), "=f"(fu1) : "l"(in0));
  std::memcpy(&out.r32[13], &fu0, 4);
  std::memcpy(&out.r32[14], &fu1, 4);
  asm volatile("mov.b64 %0, {%1, %2};" : "=d"(d_out) : "r"(u1), "r"(u0));
  std::memcpy(&out.r64[8], &d_out, 8);
  asm volatile("mov.b64 {%0, %1}, %2;" : "=r"(out.r32[15]), "=r"(out.r32[16]) : "d"(d0));
  // Preserve out.r32[0] (pred) in r64[9] and store unpacked d0 high lane cleanly:
  asm volatile("mov.b64 %0, {%1, %2, %3, %4};" : "=l"(out.r64[9]) : "h"(h3), "h"(h2), "h"(h1), "h"(h0));
  asm volatile("mov.b64 {%0, %1, %2, %3}, %4;"
               : "=h"(out.r16[8]), "=h"(out.r16[9]), "=h"(out.r16[10]), "=h"(out.r16[11]) : "l"(in1));
}

#ifdef __CUDACC__
__global__ void eval_kernel(const uint64_t* in0, const uint64_t* in1, CaseOut* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) eval_one(in0[idx], in1[idx], out[idx]);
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
      0ULL, 1ULL, 0x7FF8000000000001ULL, 0xFFF8000012345678ULL,
      0x7FC00001FF800000ULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL,
      0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL, 0x0000FFFF00008000ULL,
  };
  constexpr int NE = int(sizeof(edges) / sizeof(edges[0]));

  std::vector<uint64_t> h0(N), h1(N);
  uint64_t rng = 0x55aa55aa12345678ULL;
  int idx = 0;
  for (int i = 0; i < NE && idx < N; ++i) {
    for (int j = 0; j < NE && idx < N; ++j) {
      h0[idx] = edges[i];
      h1[idx] = edges[j];
      ++idx;
    }
  }
  while (idx < N) {
    h0[idx] = splitmix64(rng);
    h1[idx] = splitmix64(rng);
    ++idx;
  }

  std::vector<CaseOut> h_out(N);
  std::memset(h_out.data(), 0, h_out.size() * sizeof(CaseOut));

#ifdef __CUDACC__
  uint64_t *d0 = nullptr, *d1 = nullptr;
  CaseOut* dout = nullptr;
  if (cudaMalloc(&d0, N * sizeof(uint64_t)) != cudaSuccess ||
      cudaMalloc(&d1, N * sizeof(uint64_t)) != cudaSuccess ||
      cudaMalloc(&dout, N * sizeof(CaseOut)) != cudaSuccess) return 3;
  cudaMemcpy(d0, h0.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d1, h1.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice);
  eval_kernel<<<N / 32, 32>>>(d0, d1, dout);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), dout, N * sizeof(CaseOut), cudaMemcpyDeviceToHost);
  cudaFree(d0); cudaFree(d1); cudaFree(dout);
#else
  emu::run_grid(dim3(N / 32), dim3(32), 0, [&]() {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (k < N) eval_one(h0[k], h1[k], h_out[k]);
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(CaseOut);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
