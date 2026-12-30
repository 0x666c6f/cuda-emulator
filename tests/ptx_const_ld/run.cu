// SPDX-License-Identifier: Apache-2.0
// Non-aliased per-form GB10 & CPU differential verification for PTX-CONST-LD-01:
// All 39 ptxas sm_121a ld.const[.{v2,v4}].* forms + 1 uniform-broadcast slot
// = 40 Rec128 slots/thread x 32 threads x 16 B = 20,480 bytes (zero hash folding).

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EMU_HOST_DEV __device__
#else
#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "ptx_traps.h"
#include "ptx_inline.h"
#define EMU_HOST_DEV
#endif

struct alignas(16) Rec128 {
  uint64_t lo;
  uint64_t hi;
};

static constexpr int kThreads = 32;
static constexpr int kSlots = 40;

#ifdef __CUDACC__
__constant__ alignas(16) uint8_t c_bank[1024];
#else
alignas(16) static uint8_t c_bank[1024];
#endif

static EMU_HOST_DEV inline uint32_t f2u(float f) {
  uint32_t u = 0;
  memcpy(&u, &f, 4);
  return u;
}
static EMU_HOST_DEV inline uint64_t d2u(double d) {
  uint64_t u = 0;
  memcpy(&u, &d, 8);
  return u;
}
static EMU_HOST_DEV inline Rec128 make_rec(uint64_t lo, uint64_t hi = 0) {
  Rec128 r;
  r.lo = lo;
  r.hi = hi;
  return r;
}

static EMU_HOST_DEV void kernel_body(Rec128* out) {
  const uint32_t t = threadIdx.x;
  if (t >= kThreads) return;

#ifndef __CUDACC__
  ::emu::ptx::Region const_reg(::emu::ptx::Space::constant, c_bank, sizeof(c_bank), 0x2000ULL);
#endif

  // Divergent per-lane 16-byte aligned base in c_bank[0..511]
  uint64_t gptr = reinterpret_cast<uint64_t>(&c_bank[t * 16]);
  uint64_t cp = 0;
  asm volatile("cvta.to.const.u64 %0, %1;" : "=l"(cp) : "l"(gptr));

  // Separate float/double bank in c_bank[512..1023] (sNaN, -0.0, subnormal)
  uint64_t gfptr = reinterpret_cast<uint64_t>(&c_bank[512 + t * 16]);
  uint64_t cfp = 0;
  asm volatile("cvta.to.const.u64 %0, %1;" : "=l"(cfp) : "l"(gfptr));

  // 0..2: scalar b8, u8, s8
  { uint16_t v = 0; asm volatile("ld.const.b8 %0, [%1];" : "=h"(v) : "l"(cp)); out[t * kSlots + 0] = make_rec(v); }
  { uint16_t v = 0; asm volatile("ld.const.u8 %0, [%1];" : "=h"(v) : "l"(cp)); out[t * kSlots + 1] = make_rec(v); }
  { uint16_t v = 0; asm volatile("ld.const.s8 %0, [%1];" : "=h"(v) : "l"(cp)); out[t * kSlots + 2] = make_rec(v); }

  // 3..5: scalar b16, u16, s16 (loaded into 32-bit reg to distinguish s16 sign-extension)
  { uint32_t v = 0; asm volatile("ld.const.b16 %0, [%1];" : "=r"(v) : "l"(cp)); out[t * kSlots + 3] = make_rec(v); }
  { uint32_t v = 0; asm volatile("ld.const.u16 %0, [%1];" : "=r"(v) : "l"(cp)); out[t * kSlots + 4] = make_rec(v); }
  { uint32_t v = 0; asm volatile("ld.const.s16 %0, [%1];" : "=r"(v) : "l"(cp)); out[t * kSlots + 5] = make_rec(v); }

  // 6..9: scalar b32, u32, s32, f32
  { uint32_t v = 0; asm volatile("ld.const.b32 %0, [%1];" : "=r"(v) : "l"(cp)); out[t * kSlots + 6] = make_rec(v); }
  { uint32_t v = 0; asm volatile("ld.const.u32 %0, [%1];" : "=r"(v) : "l"(cp)); out[t * kSlots + 7] = make_rec(v); }
  { uint32_t v = 0; asm volatile("ld.const.s32 %0, [%1];" : "=r"(v) : "l"(cp)); out[t * kSlots + 8] = make_rec(v); }
  { float v = 0; asm volatile("ld.const.f32 %0, [%1];" : "=f"(v) : "l"(cfp)); out[t * kSlots + 9] = make_rec(f2u(v)); }

  // 10..14: scalar b64, u64, s64, f64, b128
  { uint64_t v = 0; asm volatile("ld.const.b64 %0, [%1];" : "=l"(v) : "l"(cp)); out[t * kSlots + 10] = make_rec(v); }
  { uint64_t v = 0; asm volatile("ld.const.u64 %0, [%1];" : "=l"(v) : "l"(cp)); out[t * kSlots + 11] = make_rec(v); }
  { uint64_t v = 0; asm volatile("ld.const.s64 %0, [%1];" : "=l"(v) : "l"(cp)); out[t * kSlots + 12] = make_rec(v); }
  { double v = 0; asm volatile("ld.const.f64 %0, [%1];" : "=d"(v) : "l"(cfp)); out[t * kSlots + 13] = make_rec(d2u(v)); }
  {
    uint64_t lo = 0, hi = 0;
    asm volatile("{ .reg .b128 q; ld.const.b128 q, [%2]; mov.b128 {%0, %1}, q; }"
                 : "=l"(lo), "=l"(hi) : "l"(cp));
    out[t * kSlots + 14] = make_rec(lo, hi);
  }

  // 15..28: .v2 (14 types)
  { uint16_t a=0,b=0; asm volatile("ld.const.v2.b8 {%0,%1}, [%2];" : "=h"(a),"=h"(b) : "l"(cp)); out[t*kSlots+15] = make_rec(a, b); }
  { uint16_t a=0,b=0; asm volatile("ld.const.v2.u8 {%0,%1}, [%2];" : "=h"(a),"=h"(b) : "l"(cp)); out[t*kSlots+16] = make_rec(a, b); }
  { uint16_t a=0,b=0; asm volatile("ld.const.v2.s8 {%0,%1}, [%2];" : "=h"(a),"=h"(b) : "l"(cp)); out[t*kSlots+17] = make_rec(a, b); }
  { uint32_t a=0,b=0; asm volatile("ld.const.v2.b16 {%0,%1}, [%2];" : "=r"(a),"=r"(b) : "l"(cp)); out[t*kSlots+18] = make_rec(a, b); }
  { uint32_t a=0,b=0; asm volatile("ld.const.v2.u16 {%0,%1}, [%2];" : "=r"(a),"=r"(b) : "l"(cp)); out[t*kSlots+19] = make_rec(a, b); }
  { uint32_t a=0,b=0; asm volatile("ld.const.v2.s16 {%0,%1}, [%2];" : "=r"(a),"=r"(b) : "l"(cp)); out[t*kSlots+20] = make_rec(a, b); }
  { uint32_t a=0,b=0; asm volatile("ld.const.v2.b32 {%0,%1}, [%2];" : "=r"(a),"=r"(b) : "l"(cp)); out[t*kSlots+21] = make_rec(a, b); }
  { uint32_t a=0,b=0; asm volatile("ld.const.v2.u32 {%0,%1}, [%2];" : "=r"(a),"=r"(b) : "l"(cp)); out[t*kSlots+22] = make_rec(a, b); }
  { uint32_t a=0,b=0; asm volatile("ld.const.v2.s32 {%0,%1}, [%2];" : "=r"(a),"=r"(b) : "l"(cp)); out[t*kSlots+23] = make_rec(a, b); }
  { float a=0,b=0; asm volatile("ld.const.v2.f32 {%0,%1}, [%2];" : "=f"(a),"=f"(b) : "l"(cfp)); out[t*kSlots+24] = make_rec(f2u(a), f2u(b)); }
  { uint64_t a=0,b=0; asm volatile("ld.const.v2.b64 {%0,%1}, [%2];" : "=l"(a),"=l"(b) : "l"(cp)); out[t*kSlots+25] = make_rec(a, b); }
  { uint64_t a=0,b=0; asm volatile("ld.const.v2.u64 {%0,%1}, [%2];" : "=l"(a),"=l"(b) : "l"(cp)); out[t*kSlots+26] = make_rec(a, b); }
  { uint64_t a=0,b=0; asm volatile("ld.const.v2.s64 {%0,%1}, [%2];" : "=l"(a),"=l"(b) : "l"(cp)); out[t*kSlots+27] = make_rec(a, b); }
  { double a=0,b=0; asm volatile("ld.const.v2.f64 {%0,%1}, [%2];" : "=d"(a),"=d"(b) : "l"(cfp)); out[t*kSlots+28] = make_rec(d2u(a), d2u(b)); }

  // 29..38: .v4 (10 types <= 128-bit)
  { uint16_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.b8 {%0,%1,%2,%3}, [%4];" : "=h"(a),"=h"(b),"=h"(c),"=h"(d) : "l"(cp)); out[t*kSlots+29] = make_rec(uint64_t(a)|(uint64_t(b)<<16), uint64_t(c)|(uint64_t(d)<<16)); }
  { uint16_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.u8 {%0,%1,%2,%3}, [%4];" : "=h"(a),"=h"(b),"=h"(c),"=h"(d) : "l"(cp)); out[t*kSlots+30] = make_rec(uint64_t(a)|(uint64_t(b)<<16), uint64_t(c)|(uint64_t(d)<<16)); }
  { uint16_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.s8 {%0,%1,%2,%3}, [%4];" : "=h"(a),"=h"(b),"=h"(c),"=h"(d) : "l"(cp)); out[t*kSlots+31] = make_rec(uint64_t(a)|(uint64_t(b)<<16), uint64_t(c)|(uint64_t(d)<<16)); }
  { uint32_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(cp)); out[t*kSlots+32] = make_rec(uint64_t(a)|(uint64_t(b)<<32), uint64_t(c)|(uint64_t(d)<<32)); }
  { uint32_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.u16 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(cp)); out[t*kSlots+33] = make_rec(uint64_t(a)|(uint64_t(b)<<32), uint64_t(c)|(uint64_t(d)<<32)); }
  { uint32_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.s16 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(cp)); out[t*kSlots+34] = make_rec(uint64_t(a)|(uint64_t(b)<<32), uint64_t(c)|(uint64_t(d)<<32)); }
  { uint32_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(cp)); out[t*kSlots+35] = make_rec(uint64_t(a)|(uint64_t(b)<<32), uint64_t(c)|(uint64_t(d)<<32)); }
  { uint32_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(cp)); out[t*kSlots+36] = make_rec(uint64_t(a)|(uint64_t(b)<<32), uint64_t(c)|(uint64_t(d)<<32)); }
  { uint32_t a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(cp)); out[t*kSlots+37] = make_rec(uint64_t(a)|(uint64_t(b)<<32), uint64_t(c)|(uint64_t(d)<<32)); }
  { float a=0,b=0,c=0,d=0; asm volatile("ld.const.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(a),"=f"(b),"=f"(c),"=f"(d) : "l"(cfp)); out[t*kSlots+38] = make_rec(uint64_t(f2u(a))|(uint64_t(f2u(b))<<32), uint64_t(f2u(c))|(uint64_t(f2u(d))<<32)); }

  // 39: Uniform broadcast constant read at c_bank[512] across all 32 lanes
  {
    uint64_t gu = reinterpret_cast<uint64_t>(&c_bank[512]);
    uint64_t cu = 0;
    asm volatile("cvta.to.const.u64 %0, %1;" : "=l"(cu) : "l"(gu));
    uint32_t a=0,b=0,c=0,d=0;
    asm volatile("ld.const.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(cu));
    out[t*kSlots+39] = make_rec(uint64_t(a)|(uint64_t(b)<<32), uint64_t(c)|(uint64_t(d)<<32));
  }
}

#ifdef __CUDACC__
__global__ void const_ld_kernel(Rec128* out) {
  kernel_body(out);
}
#else
static void run_trap(const char* mode) {
  alignas(64) static uint8_t sm_backing[4096];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  if (strcmp(mode, "--unbound") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t bad = 0x9000ULL;
      uint32_t v = 0;
      asm volatile("ld.const.u32 %0, [%1];" : "=r"(v) : "l"(bad));
    });
  } else if (strcmp(mode, "--non-const-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x != 0) return;
      alignas(16) uint32_t gbuf[4] = {1, 2, 3, 4};
      ::emu::ptx::Region greg(::emu::ptx::Space::global, gbuf, sizeof(gbuf));
      uint64_t gp = reinterpret_cast<uint64_t>(gbuf);
      uint32_t v = 0;
      asm volatile("ld.const.u32 %0, [%1];" : "=r"(v) : "l"(gp));
    });
  } else if (strcmp(mode, "--misaligned-v4") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x != 0) return;
      ::emu::ptx::Region creg(::emu::ptx::Space::constant, c_bank, sizeof(c_bank), 0x2000ULL);
      uint64_t bad = 0x2004ULL;
      uint32_t a=0,b=0,c=0,d=0;
      asm volatile("ld.const.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "l"(bad));
    });
  } else if (strcmp(mode, "--misaligned-b128") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x != 0) return;
      ::emu::ptx::Region creg(::emu::ptx::Space::constant, c_bank, sizeof(c_bank), 0x2000ULL);
      uint64_t bad = 0x2008ULL;
      uint64_t lo=0,hi=0;
      asm volatile("{ .reg .b128 q; ld.const.b128 q, [%2]; mov.b128 {%0,%1}, q; }" : "=l"(lo),"=l"(hi) : "l"(bad));
    });
  } else if (strcmp(mode, "--oob-const") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x != 0) return;
      ::emu::ptx::Region creg(::emu::ptx::Space::constant, c_bank, 1016u, 0x2000ULL);
      uint64_t edge = 0x2000ULL + 1008u;  // 16-byte aligned, but only 8 bytes left in Region
      uint64_t lo=0,hi=0;
      asm volatile("{ .reg .b128 q; ld.const.b128 q, [%2]; mov.b128 {%0,%1}, q; }" : "=l"(lo),"=l"(hi) : "l"(edge));
    });
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode);
    exit(2);
  }
}
#endif

int main(int argc, char** argv) {
  alignas(16) uint8_t host_bank[1024];
  for (int i = 0; i < 512; ++i) {
    // High bit set on every byte so s8/s16 sign-extension diverges from b8/u8/b16/u16
    host_bank[i] = uint8_t(0x80u | ((i * 37u + 11u) & 0x7fu));
  }
  // Upper 512 bytes: f32/f64 special values (sNaN payloads, -0.0, subnormals)
  uint32_t* f32p = reinterpret_cast<uint32_t*>(host_bank + 512);
  for (int t = 0; t < kThreads; ++t) {
    f32p[t * 4 + 0] = 0x7fa00001u + uint32_t(t);  // f32 sNaN payload
    f32p[t * 4 + 1] = 0x80000000u;                // -0.0f
    f32p[t * 4 + 2] = 0x00000001u + uint32_t(t);  // f32 subnormal
    f32p[t * 4 + 3] = 0x7ff00000u;                // paired with upper word for f64 sNaN
  }

#ifndef __CUDACC__
  memcpy(c_bank, host_bank, sizeof(host_bank));
  if (argc >= 2 && strncmp(argv[1], "--", 2) == 0) {
    run_trap(argv[1]);
    return 0;
  }
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  alignas(64) static uint8_t sm_backing[4096];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  alignas(16) Rec128 out[kThreads * kSlots] = {};
  emu::run_grid(dim3(1), dim3(kThreads), 0, [&]() {
    kernel_body(out);
  });
#else
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  if (cudaMemcpyToSymbol(c_bank, host_bank, sizeof(host_bank)) != cudaSuccess) {
    fprintf(stderr, "cudaMemcpyToSymbol failed\n");
    return 1;
  }
  Rec128* d_out = nullptr;
  if (cudaMalloc(&d_out, sizeof(Rec128) * kThreads * kSlots) != cudaSuccess) {
    fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }
  cudaMemset(d_out, 0, sizeof(Rec128) * kThreads * kSlots);
  const_ld_kernel<<<1, kThreads>>>(d_out);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(err));
    return 1;
  }
  Rec128 out[kThreads * kSlots];
  if (cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess) {
    fprintf(stderr, "cudaMemcpy failed\n");
    return 1;
  }
  cudaFree(d_out);
#endif

  FILE* f = fopen(out_path, "wb");
  if (!f) {
    perror("fopen");
    return 1;
  }
  if (fwrite(out, sizeof(Rec128), kThreads * kSlots, f) != size_t(kThreads * kSlots)) {
    perror("fwrite");
    fclose(f);
    return 1;
  }
  fclose(f);
  return 0;
}
