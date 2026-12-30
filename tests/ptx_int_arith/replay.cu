// SPDX-License-Identifier: Apache-2.0
// Bit-exact GB10 vs CPU emulator replay for all 90 sm_121a PTX ISA 9.5 Section 9.7.1 integer arithmetic forms.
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

struct CaseIn {
  uint64_t a, b, c;
};

struct CaseOut {
  uint16_t r16[26];
  uint32_t r32[46];
  uint64_t r64[26];
};

EMU_HD uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

EMU_DEV void eval_one(const CaseIn& in, CaseOut& out) {
  const uint16_t a16 = uint16_t(in.a);
  const uint16_t b16 = uint16_t(in.b);
  const uint16_t c16 = uint16_t(in.c);
  const uint16_t nz16 = b16 ? b16 : uint16_t(1);

  const uint32_t a32 = uint32_t(in.a);
  const uint32_t b32 = uint32_t(in.b);
  const uint32_t c32 = uint32_t(in.c);
  const uint32_t nz32 = b32 ? b32 : 1u;

  const uint64_t a64 = in.a;
  const uint64_t b64 = in.b;
  const uint64_t c64 = in.c;
  const uint64_t nz64 = b64 ? b64 : 1ULL;

  int i16 = 0, i32 = 0, i64 = 0;

  // --- 16-bit forms (26 ops -> r16[0..25]) ---
  asm volatile("add.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("add.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("sub.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("sub.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("mul.lo.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("mul.lo.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("mul.hi.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("mul.hi.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("mad.lo.u16 %0, %1, %2, %3;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16), "h"(c16));
  asm volatile("mad.lo.s16 %0, %1, %2, %3;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16), "h"(c16));
  asm volatile("mad.hi.u16 %0, %1, %2, %3;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16), "h"(c16));
  asm volatile("mad.hi.s16 %0, %1, %2, %3;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16), "h"(c16));
  asm volatile("div.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(nz16));
  asm volatile("div.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(nz16));
  asm volatile("rem.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(nz16));
  asm volatile("rem.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(nz16));
  asm volatile("abs.s16 %0, %1;" : "=h"(out.r16[i16++]) : "h"(a16));
  asm volatile("neg.s16 %0, %1;" : "=h"(out.r16[i16++]) : "h"(a16));
  asm volatile("min.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("min.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("max.u16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  asm volatile("max.s16 %0, %1, %2;" : "=h"(out.r16[i16++]) : "h"(a16), "h"(b16));
  // 4 padding slots kept deterministic (zeroed) so r16 stays 4-byte aligned
  while (i16 < 26) out.r16[i16++] = 0;

  // --- 32-bit & wide-16 forms (46 ops -> r32[0..45]) ---
  asm volatile("add.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("add.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("add.sat.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("sub.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("sub.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("sub.sat.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul.lo.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul.lo.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul.hi.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul.hi.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul.wide.u16 %0, %1, %2;" : "=r"(out.r32[i32++]) : "h"(a16), "h"(b16));
  asm volatile("mul.wide.s16 %0, %1, %2;" : "=r"(out.r32[i32++]) : "h"(a16), "h"(b16));
  asm volatile("mad.lo.u32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad.lo.s32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad.hi.u32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad.hi.s32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad.hi.sat.s32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad.wide.u16 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "h"(a16), "h"(b16), "r"(c32));
  asm volatile("mad.wide.s16 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "h"(a16), "h"(b16), "r"(c32));
  asm volatile("mul24.lo.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul24.lo.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul24.hi.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mul24.hi.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("mad24.lo.u32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad24.lo.s32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad24.hi.u32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad24.hi.s32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("mad24.hi.sat.s32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("div.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(nz32));
  asm volatile("div.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(nz32));
  asm volatile("rem.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(nz32));
  asm volatile("rem.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(nz32));
  asm volatile("abs.s32 %0, %1;" : "=r"(out.r32[i32++]) : "r"(a32));
  asm volatile("neg.s32 %0, %1;" : "=r"(out.r32[i32++]) : "r"(a32));
  asm volatile("min.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("min.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("min.relu.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("max.u32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("max.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("max.relu.s32 %0, %1, %2;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32));
  asm volatile("sad.u32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  asm volatile("sad.s32 %0, %1, %2, %3;" : "=r"(out.r32[i32++]) : "r"(a32), "r"(b32), "r"(c32));
  while (i32 < 46) out.r32[i32++] = 0;

  // --- 64-bit & wide-32 forms (26 ops -> wait: 22 ops! Let's size r64[26]) ---
  asm volatile("add.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("add.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("sub.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("sub.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("mul.lo.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("mul.lo.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("mul.hi.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("mul.hi.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("mul.wide.u32 %0, %1, %2;" : "=l"(out.r64[i64++]) : "r"(a32), "r"(b32));
  asm volatile("mul.wide.s32 %0, %1, %2;" : "=l"(out.r64[i64++]) : "r"(a32), "r"(b32));
  asm volatile("mad.lo.u64 %0, %1, %2, %3;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64), "l"(c64));
  asm volatile("mad.lo.s64 %0, %1, %2, %3;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64), "l"(c64));
  asm volatile("mad.hi.u64 %0, %1, %2, %3;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64), "l"(c64));
  asm volatile("mad.hi.s64 %0, %1, %2, %3;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64), "l"(c64));
  asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(out.r64[i64++]) : "r"(a32), "r"(b32), "l"(c64));
  asm volatile("mad.wide.s32 %0, %1, %2, %3;" : "=l"(out.r64[i64++]) : "r"(a32), "r"(b32), "l"(c64));
  asm volatile("div.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(nz64));
  asm volatile("div.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(nz64));
  asm volatile("rem.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(nz64));
  asm volatile("rem.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(nz64));
  asm volatile("abs.s64 %0, %1;" : "=l"(out.r64[i64++]) : "l"(a64));
  asm volatile("neg.s64 %0, %1;" : "=l"(out.r64[i64++]) : "l"(a64));
  asm volatile("min.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("min.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("max.u64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
  asm volatile("max.s64 %0, %1, %2;" : "=l"(out.r64[i64++]) : "l"(a64), "l"(b64));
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
  if (std::strcmp(argv[1], "--div-zero") == 0) {
    uint32_t d = 0, a = 7, b = 0;
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) asm volatile("div.s32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    });
    return int(d);
  }
  if (std::strcmp(argv[1], "--rem-zero") == 0) {
    uint32_t d = 0, a = 7, b = 0;
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) asm volatile("rem.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    });
    return int(d);
  }
#endif

  // Deterministic boundary values covering 16-bit, 24-bit, 32-bit, and 64-bit signed/unsigned edges.
  const uint64_t edges[] = {
      0ULL, 1ULL, 2ULL, 7ULL, 0x7FFFULL, 0x8000ULL, 0xFFFFULL,
      0x7FFFFFULL, 0x800000ULL, 0xFFFFFFULL, 0x1000000ULL,
      0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
      0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL,
      0xFFFFFFFFFFFFFFFEULL, 0x00000000FFFFFFFEULL, 0x8000000080008000ULL,
  };
  constexpr int NE = int(sizeof(edges) / sizeof(edges[0]));

  std::vector<CaseIn> h_in(N);
  uint64_t rng = 0x123456789abcdef0ULL;
  int idx = 0;
  for (int i = 0; i < NE && idx < N; ++i) {
    for (int j = 0; j < NE && idx < N; ++j) {
      h_in[idx++] = {edges[i], edges[j], edges[(i + j * 3) % NE]};
    }
  }
  while (idx < N) {
    h_in[idx++] = {splitmix64(rng), splitmix64(rng), splitmix64(rng)};
  }

  std::vector<CaseOut> h_out(N);
  std::memset(h_out.data(), 0, h_out.size() * sizeof(CaseOut));

#ifdef __CUDACC__
  CaseIn* d_in = nullptr;
  CaseOut* d_out = nullptr;
  if (cudaMalloc(&d_in, h_in.size() * sizeof(CaseIn)) != cudaSuccess ||
      cudaMalloc(&d_out, h_out.size() * sizeof(CaseOut)) != cudaSuccess) return 3;
  if (cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(CaseIn), cudaMemcpyHostToDevice) != cudaSuccess) return 4;
  eval_kernel<<<N / 32, 32>>>(d_in, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 5;
  if (cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(CaseOut), cudaMemcpyDeviceToHost) != cudaSuccess) return 6;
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
