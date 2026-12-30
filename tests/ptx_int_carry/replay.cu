// SPDX-License-Identifier: Apache-2.0
// Bit-exact GB10 vs CPU emulator replay for all 56 sm_121a PTX ISA 9.5 Section 9.7.2 carry-chain forms,
// including multi-limb chains, 16-bit top-limb consumers, mixed add/sub carry polarity, and cross-lane isolation.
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

constexpr int BLOCKS = 4;
constexpr int THREADS = 128;
constexpr int N = BLOCKS * THREADS;

struct CaseIn {
  uint64_t a0, a1, b0, b1, c0, c1;
};

struct CaseOut {
  uint16_t r16[8];
  uint32_t r32[34];
  uint64_t r64[26];
};

EMU_HD uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

EMU_DEV void eval_one(const CaseIn& in, CaseOut& out) {
  const uint16_t a16 = uint16_t(in.a0), b16 = uint16_t(in.b0), c16 = uint16_t(in.c0);
  const uint32_t a0 = uint32_t(in.a0), a1 = uint32_t(in.a1);
  const uint32_t b0 = uint32_t(in.b0), b1 = uint32_t(in.b1);
  const uint32_t c0 = uint32_t(in.c0), c1 = uint32_t(in.c1);
  const uint64_t A0 = in.a0, A1 = in.a1;
  const uint64_t B0 = in.b0, B1 = in.b1;
  const uint64_t C0 = in.c0, C1 = in.c1;

  // --- 32-bit add/sub chains (u32, s32) ---
  asm volatile(
      "add.cc.u32 %0, %3, %4;\n"
      "addc.cc.u32 %1, %5, %6;\n"
      "addc.u32 %2, %7, %8;"
      : "=r"(out.r32[0]), "=r"(out.r32[1]), "=r"(out.r32[2])
      : "r"(a0), "r"(b0), "r"(a1), "r"(b1), "r"(c0), "r"(c1));

  asm volatile(
      "add.cc.s32 %0, %3, %4;\n"
      "addc.cc.s32 %1, %5, %6;\n"
      "addc.s32 %2, %7, %8;"
      : "=r"(out.r32[3]), "=r"(out.r32[4]), "=r"(out.r32[5])
      : "r"(a0), "r"(b0), "r"(a1), "r"(b1), "r"(c0), "r"(c1));

  asm volatile(
      "sub.cc.u32 %0, %3, %4;\n"
      "subc.cc.u32 %1, %5, %6;\n"
      "subc.u32 %2, %7, %8;"
      : "=r"(out.r32[6]), "=r"(out.r32[7]), "=r"(out.r32[8])
      : "r"(a0), "r"(b0), "r"(a1), "r"(b1), "r"(c0), "r"(c1));

  asm volatile(
      "sub.cc.s32 %0, %3, %4;\n"
      "subc.cc.s32 %1, %5, %6;\n"
      "subc.s32 %2, %7, %8;"
      : "=r"(out.r32[9]), "=r"(out.r32[10]), "=r"(out.r32[11])
      : "r"(a0), "r"(b0), "r"(a1), "r"(b1), "r"(c0), "r"(c1));

  // --- 32-bit mad/madc chains (lo/hi, u32/s32) ---
  asm volatile(
      "mad.lo.cc.u32 %0, %4, %5, %6;\n"
      "madc.hi.cc.u32 %1, %4, %5, %7;\n"
      "madc.lo.cc.u32 %2, %8, %9, %6;\n"
      "madc.hi.u32 %3, %8, %9, %7;"
      : "=r"(out.r32[12]), "=r"(out.r32[13]), "=r"(out.r32[14]), "=r"(out.r32[15])
      : "r"(a0), "r"(b0), "r"(c0), "r"(c1), "r"(a1), "r"(b1));

  asm volatile(
      "mad.hi.cc.u32 %0, %2, %3, %4;\n"
      "madc.lo.u32 %1, %5, %6, %7;"
      : "=r"(out.r32[16]), "=r"(out.r32[17])
      : "r"(a0), "r"(b0), "r"(c0), "r"(a1), "r"(b1), "r"(c1));

  asm volatile(
      "mad.lo.cc.s32 %0, %4, %5, %6;\n"
      "madc.hi.cc.s32 %1, %4, %5, %7;\n"
      "madc.lo.cc.s32 %2, %8, %9, %6;\n"
      "madc.hi.s32 %3, %8, %9, %7;"
      : "=r"(out.r32[18]), "=r"(out.r32[19]), "=r"(out.r32[20]), "=r"(out.r32[21])
      : "r"(a0), "r"(b0), "r"(c0), "r"(c1), "r"(a1), "r"(b1));

  asm volatile(
      "mad.hi.cc.s32 %0, %2, %3, %4;\n"
      "madc.lo.s32 %1, %5, %6, %7;"
      : "=r"(out.r32[22]), "=r"(out.r32[23])
      : "r"(a0), "r"(b0), "r"(c0), "r"(a1), "r"(b1), "r"(c1));

  // --- Mixed add.cc -> subc and sub.cc -> addc (verify exact GB10 CC.CF polarity!) ---
  asm volatile("add.cc.u32 %0, %2, %3; subc.u32 %1, %4, %5;"
      : "=r"(out.r32[24]), "=r"(out.r32[25])
      : "r"(a0), "r"(b0), "r"(a1), "r"(b1));

  asm volatile(
      "sub.cc.u32 %0, %2, %3;\n"
      "addc.u32 %1, %4, %5;"
      : "=r"(out.r32[26]), "=r"(out.r32[27])
      : "r"(a0), "r"(b0), "r"(a1), "r"(b1));

  // --- Cross-lane isolation check across __syncthreads() ---
  const uint32_t lane = threadIdx.x & 31u;
  uint32_t iso_lo = 0, iso_hi = 0;
  const uint32_t iso_a = (lane & 1u) ? 0xFFFFFFFFu : 0x00000001u;
  const uint32_t iso_b = (lane & 1u) ? 0x00000001u : 0x00000001u;
  asm volatile(
      "add.cc.u32 %0, %2, %3;\n"
      "addc.u32 %1, %4, %5;"
      : "=r"(iso_lo), "=r"(iso_hi)
      : "r"(iso_a), "r"(iso_b), "r"(lane), "r"(a0));
  __syncthreads();
  uint32_t iso2_lo = 0, iso2_hi = 0;
  asm volatile(
      "sub.cc.u32 %0, %2, %3;\n"
      "subc.u32 %1, %4, %5;"
      : "=r"(iso2_lo), "=r"(iso2_hi)
      : "r"(iso_b), "r"(iso_a), "r"(a1), "r"(lane));
  out.r32[28] = iso_lo;
  out.r32[29] = iso_hi;
  out.r32[30] = iso2_lo;
  out.r32[31] = iso2_hi;
  out.r32[32] = 0;
  out.r32[33] = 0;

  // --- 16-bit top-limb consumers (all 8 sm_121a-accepted u16/s16 consumer forms) ---
  uint32_t tmp = 0;
  asm volatile("add.cc.u32 %0, %2, %3; addc.u16 %1, %4, %5;"
               : "=r"(tmp), "=h"(out.r16[0]) : "r"(a0), "r"(b0), "h"(a16), "h"(b16));
  asm volatile("add.cc.s32 %0, %2, %3; addc.s16 %1, %4, %5;"
               : "=r"(tmp), "=h"(out.r16[1]) : "r"(a0), "r"(b0), "h"(a16), "h"(b16));
  asm volatile("sub.cc.u32 %0, %2, %3; subc.u16 %1, %4, %5;"
               : "=r"(tmp), "=h"(out.r16[2]) : "r"(a0), "r"(b0), "h"(a16), "h"(b16));
  asm volatile("sub.cc.s32 %0, %2, %3; subc.s16 %1, %4, %5;"
               : "=r"(tmp), "=h"(out.r16[3]) : "r"(a0), "r"(b0), "h"(a16), "h"(b16));
  asm volatile("mad.lo.cc.u32 %0, %2, %3, %4; madc.lo.u16 %1, %5, %6, %7;"
               : "=r"(tmp), "=h"(out.r16[4]) : "r"(a0), "r"(b0), "r"(c0), "h"(a16), "h"(b16), "h"(c16));
  asm volatile("mad.lo.cc.s32 %0, %2, %3, %4; madc.lo.s16 %1, %5, %6, %7;"
               : "=r"(tmp), "=h"(out.r16[5]) : "r"(a0), "r"(b0), "r"(c0), "h"(a16), "h"(b16), "h"(c16));
  asm volatile("mad.hi.cc.u32 %0, %2, %3, %4; madc.hi.u16 %1, %5, %6, %7;"
               : "=r"(tmp), "=h"(out.r16[6]) : "r"(a0), "r"(b0), "r"(c0), "h"(a16), "h"(b16), "h"(c16));
  asm volatile("mad.hi.cc.s32 %0, %2, %3, %4; madc.hi.s16 %1, %5, %6, %7;"
               : "=r"(tmp), "=h"(out.r16[7]) : "r"(a0), "r"(b0), "r"(c0), "h"(a16), "h"(b16), "h"(c16));

  // --- 64-bit add/sub/mad/madc chains (u64, s64) ---
  asm volatile(
      "add.cc.u64 %0, %3, %4;\n"
      "addc.cc.u64 %1, %5, %6;\n"
      "addc.u64 %2, %7, %8;"
      : "=l"(out.r64[0]), "=l"(out.r64[1]), "=l"(out.r64[2])
      : "l"(A0), "l"(B0), "l"(A1), "l"(B1), "l"(C0), "l"(C1));

  asm volatile(
      "add.cc.s64 %0, %3, %4;\n"
      "addc.cc.s64 %1, %5, %6;\n"
      "addc.s64 %2, %7, %8;"
      : "=l"(out.r64[3]), "=l"(out.r64[4]), "=l"(out.r64[5])
      : "l"(A0), "l"(B0), "l"(A1), "l"(B1), "l"(C0), "l"(C1));

  asm volatile(
      "sub.cc.u64 %0, %3, %4;\n"
      "subc.cc.u64 %1, %5, %6;\n"
      "subc.u64 %2, %7, %8;"
      : "=l"(out.r64[6]), "=l"(out.r64[7]), "=l"(out.r64[8])
      : "l"(A0), "l"(B0), "l"(A1), "l"(B1), "l"(C0), "l"(C1));

  asm volatile(
      "sub.cc.s64 %0, %3, %4;\n"
      "subc.cc.s64 %1, %5, %6;\n"
      "subc.s64 %2, %7, %8;"
      : "=l"(out.r64[9]), "=l"(out.r64[10]), "=l"(out.r64[11])
      : "l"(A0), "l"(B0), "l"(A1), "l"(B1), "l"(C0), "l"(C1));

  asm volatile(
      "mad.lo.cc.u64 %0, %4, %5, %6;\n"
      "madc.hi.cc.u64 %1, %4, %5, %7;\n"
      "madc.lo.cc.u64 %2, %8, %9, %6;\n"
      "madc.hi.u64 %3, %8, %9, %7;"
      : "=l"(out.r64[12]), "=l"(out.r64[13]), "=l"(out.r64[14]), "=l"(out.r64[15])
      : "l"(A0), "l"(B0), "l"(C0), "l"(C1), "l"(A1), "l"(B1));

  asm volatile(
      "mad.hi.cc.u64 %0, %2, %3, %4;\n"
      "madc.lo.u64 %1, %5, %6, %7;"
      : "=l"(out.r64[16]), "=l"(out.r64[17])
      : "l"(A0), "l"(B0), "l"(C0), "l"(A1), "l"(B1), "l"(C1));

  asm volatile(
      "mad.lo.cc.s64 %0, %4, %5, %6;\n"
      "madc.hi.cc.s64 %1, %4, %5, %7;\n"
      "madc.lo.cc.s64 %2, %8, %9, %6;\n"
      "madc.hi.s64 %3, %8, %9, %7;"
      : "=l"(out.r64[18]), "=l"(out.r64[19]), "=l"(out.r64[20]), "=l"(out.r64[21])
      : "l"(A0), "l"(B0), "l"(C0), "l"(C1), "l"(A1), "l"(B1));

  asm volatile(
      "mad.hi.cc.s64 %0, %2, %3, %4;\n"
      "madc.lo.s64 %1, %5, %6, %7;"
      : "=l"(out.r64[22]), "=l"(out.r64[23])
      : "l"(A0), "l"(B0), "l"(C0), "l"(A1), "l"(B1), "l"(C1));

  out.r64[24] = 0;
  out.r64[25] = 0;
}

#ifdef __CUDACC__
__global__ void eval_kernel(const CaseIn* in, CaseOut* out) {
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
      0ULL, 1ULL, 2ULL, 0x7FFFULL, 0x8000ULL, 0xFFFFULL,
      0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
      0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL,
      0xFFFFFFFFFFFFFFFEULL, 0x0000000100000000ULL, 0x80000000FFFFFFFFULL,
      0xFFFFFFFF80000000ULL,
  };
  constexpr int NE = int(sizeof(edges) / sizeof(edges[0]));

  std::vector<CaseIn> h_in(N);
  uint64_t rng = 0xfeedfacecafebeefULL;
  int idx = 0;
  for (int i = 0; i < NE && idx < N; ++i) {
    for (int j = 0; j < NE && idx < N; ++j) {
      h_in[idx++] = {edges[i], edges[(i + 3) % NE], edges[j], edges[(j + 5) % NE],
                     edges[(i + j) % NE], edges[(i * 7 + j) % NE]};
    }
  }
  while (idx < N) {
    h_in[idx++] = {splitmix64(rng), splitmix64(rng), splitmix64(rng),
                   splitmix64(rng), splitmix64(rng), splitmix64(rng)};
  }

  std::vector<CaseOut> h_out(N);
  std::memset(h_out.data(), 0, h_out.size() * sizeof(CaseOut));

#ifdef __CUDACC__
  CaseIn* d_in = nullptr;
  CaseOut* d_out = nullptr;
  if (cudaMalloc(&d_in, h_in.size() * sizeof(CaseIn)) != cudaSuccess ||
      cudaMalloc(&d_out, h_out.size() * sizeof(CaseOut)) != cudaSuccess) return 3;
  if (cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(CaseIn), cudaMemcpyHostToDevice) != cudaSuccess) return 4;
  eval_kernel<<<BLOCKS, THREADS>>>(d_in, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 5;
  if (cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(CaseOut), cudaMemcpyDeviceToHost) != cudaSuccess) return 6;
  cudaFree(d_in);
  cudaFree(d_out);
#else
  emu::run_grid(dim3(BLOCKS), dim3(THREADS), 0, [&]() {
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
