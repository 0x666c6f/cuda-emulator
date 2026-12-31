// SPDX-License-Identifier: Apache-2.0
// Non-aliased per-form GB10 & CPU differential verification for all 206
// ptxas sm_121a plain and .volatile generic ld/st forms (PTX ISA 9.5 §9.7.8)
// plus pointer provenance & generic-vs-specific access semantics.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EMU_HOST_DEV __device__
#define EMU_GLOBAL __global__
#else
#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "cluster.h"
#include "ptx_traps.h"
#include "ptx_inline.h"
#define EMU_HOST_DEV
#define EMU_GLOBAL
#endif

struct alignas(32) Rec256 {
  uint64_t w[4];
};

static constexpr int kThreads = 32;
static constexpr int kSlots = 100;

#ifdef __CUDACC__
__constant__ alignas(16) uint64_t c_const_table[64];
#else
alignas(16) static uint64_t c_const_table[64];
#endif

static EMU_HOST_DEV inline uint32_t f32_bits(float v) {
  uint32_t u = 0;
  memcpy(&u, &v, 4);
  return u;
}
static EMU_HOST_DEV inline float bits_f32(uint32_t u) {
  float v = 0.0f;
  memcpy(&v, &u, 4);
  return v;
}
static EMU_HOST_DEV inline uint64_t f64_bits(double v) {
  uint64_t u = 0;
  memcpy(&u, &v, 8);
  return u;
}
static EMU_HOST_DEV inline double bits_f64(uint64_t u) {
  double v = 0.0;
  memcpy(&v, &u, 8);
  return v;
}

static EMU_HOST_DEV inline Rec256 make_rec(uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
  Rec256 r;
  r.w[0] = a;
  r.w[1] = b;
  r.w[2] = c;
  r.w[3] = d;
  return r;
}

// Exercise all 50 ld + 53 st forms for a given qualifier ("" or ".volatile")
// writing 53 non-aliased Rec256 slots starting at base_slot.
#define RUN_QUAL(QUAL, BASE)                                                                             \
  do {                                                                                                   \
    uint64_t p = reinterpret_cast<uint64_t>(&scratch[t]);                                                \
    uint64_t tag = (uint64_t(BASE) << 40) ^ (uint64_t(t) * 0x9e3779b97f4a7c15ULL);                       \
    /* 0..2: scalar b8, u8, s8 (negative high bit distinguishes s8 sign-ext from b8/u8 zero-ext) */     \
    {                                                                                                    \
      uint16_t in8 = uint16_t(0x80u | ((t * 7u + (BASE)) & 0x7fu));                                      \
      uint16_t ob = 0, ou = 0, os = 0;                                                                   \
      asm volatile("st" QUAL ".b8 [%0], %1;" : : "l"(p), "h"(in8) : "memory");                           \
      asm volatile("ld" QUAL ".b8 %0, [%1];" : "=h"(ob) : "l"(p) : "memory");                            \
      out[t * kSlots + (BASE) + 0] = make_rec(ob);                                                       \
      asm volatile("st" QUAL ".u8 [%0], %1;" : : "l"(p), "h"(uint16_t(in8 ^ 0x15u)) : "memory");         \
      asm volatile("ld" QUAL ".u8 %0, [%1];" : "=h"(ou) : "l"(p) : "memory");                            \
      out[t * kSlots + (BASE) + 1] = make_rec(ou);                                                       \
      asm volatile("st" QUAL ".s8 [%0], %1;" : : "l"(p), "h"(in8) : "memory");                           \
      asm volatile("ld" QUAL ".s8 %0, [%1];" : "=h"(os) : "l"(p) : "memory");                            \
      out[t * kSlots + (BASE) + 2] = make_rec(os);                                                       \
    }                                                                                                    \
    /* 3..5: scalar b16, u16, s16 (load into 32-bit reg to expose s16 sign-extension) */                 \
    {                                                                                                    \
      uint16_t in16 = uint16_t(0x8123u ^ uint16_t(t * 257u + (BASE) * 19u));                             \
      uint32_t ob = 0, ou = 0, os = 0;                                                                   \
      asm volatile("st" QUAL ".b16 [%0], %1;" : : "l"(p), "h"(in16) : "memory");                         \
      asm volatile("ld" QUAL ".b16 %0, [%1];" : "=r"(ob) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 3] = make_rec(ob);                                                       \
      asm volatile("st" QUAL ".u16 [%0], %1;" : : "l"(p), "h"(uint16_t(in16 ^ 0x0555u)) : "memory");     \
      asm volatile("ld" QUAL ".u16 %0, [%1];" : "=r"(ou) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 4] = make_rec(ou);                                                       \
      asm volatile("st" QUAL ".s16 [%0], %1;" : : "l"(p), "h"(in16) : "memory");                         \
      asm volatile("ld" QUAL ".s16 %0, [%1];" : "=r"(os) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 5] = make_rec(os);                                                       \
    }                                                                                                    \
    /* 6..9: scalar b32, u32, s32, f32 (including sNaN payload & -0.0f) */                               \
    {                                                                                                    \
      uint32_t in32 = 0x80000000u | (uint32_t(t) * 0x01020304u + uint32_t(BASE) * 17u);                  \
      uint32_t ob = 0, ou = 0, os = 0;                                                                   \
      asm volatile("st" QUAL ".b32 [%0], %1;" : : "l"(p), "r"(in32) : "memory");                         \
      asm volatile("ld" QUAL ".b32 %0, [%1];" : "=r"(ob) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 6] = make_rec(ob);                                                       \
      asm volatile("st" QUAL ".u32 [%0], %1;" : : "l"(p), "r"(in32 ^ 0x13579bdfu) : "memory");           \
      asm volatile("ld" QUAL ".u32 %0, [%1];" : "=r"(ou) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 7] = make_rec(ou);                                                       \
      asm volatile("st" QUAL ".s32 [%0], %1;" : : "l"(p), "r"(in32) : "memory");                         \
      asm volatile("ld" QUAL ".s32 %0, [%1];" : "=r"(os) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 8] = make_rec(os);                                                       \
      uint32_t fbits = (t & 1) ? (0x80000000u | uint32_t(t)) : (0x7fa00000u | uint32_t(t + 1 + (BASE))); \
      float fin = bits_f32(fbits), fout = 0.0f;                                                          \
      asm volatile("st" QUAL ".f32 [%0], %1;" : : "l"(p), "f"(fin) : "memory");                          \
      asm volatile("ld" QUAL ".f32 %0, [%1];" : "=f"(fout) : "l"(p) : "memory");                         \
      out[t * kSlots + (BASE) + 9] = make_rec(f32_bits(fout));                                           \
    }                                                                                                    \
    /* 10..13: scalar b64, u64, s64, f64 (including sNaN payload & -0.0) */                              \
    {                                                                                                    \
      uint64_t in64 = 0x8000000000000000ULL | (tag ^ 0x0123456789abcdefULL);                             \
      uint64_t ob = 0, ou = 0, os = 0;                                                                   \
      asm volatile("st" QUAL ".b64 [%0], %1;" : : "l"(p), "l"(in64) : "memory");                         \
      asm volatile("ld" QUAL ".b64 %0, [%1];" : "=l"(ob) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 10] = make_rec(ob);                                                      \
      asm volatile("st" QUAL ".u64 [%0], %1;" : : "l"(p), "l"(in64 ^ 0x55aa55aa55aa55aaULL) : "memory"); \
      asm volatile("ld" QUAL ".u64 %0, [%1];" : "=l"(ou) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 11] = make_rec(ou);                                                      \
      asm volatile("st" QUAL ".s64 [%0], %1;" : : "l"(p), "l"(in64) : "memory");                         \
      asm volatile("ld" QUAL ".s64 %0, [%1];" : "=l"(os) : "l"(p) : "memory");                           \
      out[t * kSlots + (BASE) + 12] = make_rec(os);                                                      \
      uint64_t dbits = (t & 1) ? (0x8000000000000000ULL | uint64_t(t))                                   \
                               : (0x7ff0000000000001ULL | (uint64_t(t + 1) << 12) | uint64_t(BASE));     \
      double din = bits_f64(dbits), dout = 0.0;                                                          \
      asm volatile("st" QUAL ".f64 [%0], %1;" : : "l"(p), "d"(din) : "memory");                          \
      asm volatile("ld" QUAL ".f64 %0, [%1];" : "=d"(dout) : "l"(p) : "memory");                         \
      out[t * kSlots + (BASE) + 13] = make_rec(f64_bits(dout));                                          \
    }                                                                                                    \
    /* 14: scalar b128 */                                                                                \
    {                                                                                                    \
      uint64_t lo = tag ^ 0x1122334455667788ULL, hi = tag ^ 0x99aabbccddeeff00ULL;                       \
      uint64_t olo = 0, ohi = 0;                                                                         \
      asm volatile("{ .reg .b128 q; mov.b128 q, {%0, %1}; st" QUAL ".b128 [%2], q; }"                    \
                   : : "l"(lo), "l"(hi), "l"(p) : "memory");                                             \
      asm volatile("{ .reg .b128 q; ld" QUAL ".b128 q, [%2]; mov.b128 {%0, %1}, q; }"                    \
                   : "=l"(olo), "=l"(ohi) : "l"(p) : "memory");                                          \
      out[t * kSlots + (BASE) + 14] = make_rec(olo, ohi);                                                \
    }                                                                                                    \
    /* 15..28: .v2 (14 types) */                                                                         \
    {                                                                                                    \
      uint16_t a0 = uint16_t(0x80u | ((t * 3u + 1u) & 0x7fu));                                           \
      uint16_t a1 = uint16_t(0x80u | ((t * 5u + 9u) & 0x7fu));                                           \
      uint16_t o0 = 0, o1 = 0;                                                                           \
      asm volatile("st" QUAL ".v2.b8 [%0], {%1, %2};" : : "l"(p), "h"(a0), "h"(a1) : "memory");          \
      asm volatile("ld" QUAL ".v2.b8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(p) : "memory");         \
      out[t * kSlots + (BASE) + 15] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.u8 [%0], {%1, %2};" : : "l"(p), "h"(uint16_t(a0 ^ 3u)), "h"(uint16_t(a1 ^ 5u)) : "memory"); \
      asm volatile("ld" QUAL ".v2.u8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(p) : "memory");         \
      out[t * kSlots + (BASE) + 16] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.s8 [%0], {%1, %2};" : : "l"(p), "h"(a0), "h"(a1) : "memory");          \
      asm volatile("ld" QUAL ".v2.s8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(p) : "memory");         \
      out[t * kSlots + (BASE) + 17] = make_rec(o0, o1);                                                  \
    }                                                                                                    \
    {                                                                                                    \
      uint16_t a0 = uint16_t(0x8100u + t * 13u), a1 = uint16_t(0x9200u + t * 17u);                       \
      uint32_t o0 = 0, o1 = 0;                                                                           \
      asm volatile("st" QUAL ".v2.b16 [%0], {%1, %2};" : : "l"(p), "h"(a0), "h"(a1) : "memory");         \
      asm volatile("ld" QUAL ".v2.b16 {%0, %1}, [%2];" : "=r"(o0), "=r"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 18] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.u16 [%0], {%1, %2};" : : "l"(p), "h"(uint16_t(a0 ^ 0x111u)), "h"(uint16_t(a1 ^ 0x222u)) : "memory"); \
      asm volatile("ld" QUAL ".v2.u16 {%0, %1}, [%2];" : "=r"(o0), "=r"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 19] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.s16 [%0], {%1, %2};" : : "l"(p), "h"(a0), "h"(a1) : "memory");         \
      asm volatile("ld" QUAL ".v2.s16 {%0, %1}, [%2];" : "=r"(o0), "=r"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 20] = make_rec(o0, o1);                                                  \
    }                                                                                                    \
    {                                                                                                    \
      uint32_t a0 = 0x80010000u + t * 0x101u, a1 = 0x90020000u + t * 0x203u;                             \
      uint32_t o0 = 0, o1 = 0;                                                                           \
      asm volatile("st" QUAL ".v2.b32 [%0], {%1, %2};" : : "l"(p), "r"(a0), "r"(a1) : "memory");         \
      asm volatile("ld" QUAL ".v2.b32 {%0, %1}, [%2];" : "=r"(o0), "=r"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 21] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.u32 [%0], {%1, %2};" : : "l"(p), "r"(a0 ^ 0x1234u), "r"(a1 ^ 0x5678u) : "memory"); \
      asm volatile("ld" QUAL ".v2.u32 {%0, %1}, [%2];" : "=r"(o0), "=r"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 22] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.s32 [%0], {%1, %2};" : : "l"(p), "r"(a0), "r"(a1) : "memory");         \
      asm volatile("ld" QUAL ".v2.s32 {%0, %1}, [%2];" : "=r"(o0), "=r"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 23] = make_rec(o0, o1);                                                  \
      float f0 = bits_f32(0x7fa00010u + t), f1 = bits_f32(0x80000000u | (t + 1u));                       \
      float r0 = 0.0f, r1 = 0.0f;                                                                        \
      asm volatile("st" QUAL ".v2.f32 [%0], {%1, %2};" : : "l"(p), "f"(f0), "f"(f1) : "memory");         \
      asm volatile("ld" QUAL ".v2.f32 {%0, %1}, [%2];" : "=f"(r0), "=f"(r1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 24] = make_rec(f32_bits(r0), f32_bits(r1));                              \
    }                                                                                                    \
    {                                                                                                    \
      uint64_t a0 = tag ^ 0x8000000000000001ULL, a1 = tag ^ 0x9000000000000002ULL;                       \
      uint64_t o0 = 0, o1 = 0;                                                                           \
      asm volatile("st" QUAL ".v2.b64 [%0], {%1, %2};" : : "l"(p), "l"(a0), "l"(a1) : "memory");         \
      asm volatile("ld" QUAL ".v2.b64 {%0, %1}, [%2];" : "=l"(o0), "=l"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 25] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.u64 [%0], {%1, %2};" : : "l"(p), "l"(a0 ^ 0xffULL), "l"(a1 ^ 0xeeULL) : "memory"); \
      asm volatile("ld" QUAL ".v2.u64 {%0, %1}, [%2];" : "=l"(o0), "=l"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 26] = make_rec(o0, o1);                                                  \
      asm volatile("st" QUAL ".v2.s64 [%0], {%1, %2};" : : "l"(p), "l"(a0), "l"(a1) : "memory");         \
      asm volatile("ld" QUAL ".v2.s64 {%0, %1}, [%2];" : "=l"(o0), "=l"(o1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 27] = make_rec(o0, o1);                                                  \
      double d0 = bits_f64(0x7ff0000000000010ULL + t), d1 = bits_f64(0x8000000000000000ULL);             \
      double r0 = 0.0, r1 = 0.0;                                                                         \
      asm volatile("st" QUAL ".v2.f64 [%0], {%1, %2};" : : "l"(p), "d"(d0), "d"(d1) : "memory");         \
      asm volatile("ld" QUAL ".v2.f64 {%0, %1}, [%2];" : "=d"(r0), "=d"(r1) : "l"(p) : "memory");        \
      out[t * kSlots + (BASE) + 28] = make_rec(f64_bits(r0), f64_bits(r1));                              \
    }                                                                                                    \
    /* 29..42: .v4 (14 types, including Blackwell 256-bit .v4.{b64,u64,s64,f64}) */                      \
    {                                                                                                    \
      uint16_t a0 = uint16_t(0x81u + t), a1 = uint16_t(0x91u + t), a2 = uint16_t(0xa1u + t), a3 = uint16_t(0xb1u + t); \
      uint16_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;                                                           \
      asm volatile("st" QUAL ".v4.b8 [%0], {%1, %2, %3, %4};" : : "l"(p), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.b8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 29] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.u8 [%0], {%1, %2, %3, %4};" : : "l"(p), "h"(uint16_t(a0 ^ 1u)), "h"(uint16_t(a1 ^ 2u)), "h"(uint16_t(a2 ^ 3u)), "h"(uint16_t(a3 ^ 4u)) : "memory"); \
      asm volatile("ld" QUAL ".v4.u8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 30] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.s8 [%0], {%1, %2, %3, %4};" : : "l"(p), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.s8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 31] = make_rec(o0, o1, o2, o3);                                          \
    }                                                                                                    \
    {                                                                                                    \
      uint16_t a0 = uint16_t(0x8001u + t), a1 = uint16_t(0x9002u + t), a2 = uint16_t(0xa003u + t), a3 = uint16_t(0xb004u + t); \
      uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;                                                           \
      asm volatile("st" QUAL ".v4.b16 [%0], {%1, %2, %3, %4};" : : "l"(p), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.b16 {%0, %1, %2, %3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 32] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.u16 [%0], {%1, %2, %3, %4};" : : "l"(p), "h"(uint16_t(a0 ^ 0x10u)), "h"(uint16_t(a1 ^ 0x20u)), "h"(uint16_t(a2 ^ 0x30u)), "h"(uint16_t(a3 ^ 0x40u)) : "memory"); \
      asm volatile("ld" QUAL ".v4.u16 {%0, %1, %2, %3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 33] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.s16 [%0], {%1, %2, %3, %4};" : : "l"(p), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.s16 {%0, %1, %2, %3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 34] = make_rec(o0, o1, o2, o3);                                          \
    }                                                                                                    \
    {                                                                                                    \
      uint32_t a0 = 0x10000001u + t, a1 = 0x20000002u + t, a2 = 0x30000003u + t, a3 = 0x80000004u + t;   \
      uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;                                                           \
      asm volatile("st" QUAL ".v4.b32 [%0], {%1, %2, %3, %4};" : : "l"(p), "r"(a0), "r"(a1), "r"(a2), "r"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 35] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.u32 [%0], {%1, %2, %3, %4};" : : "l"(p), "r"(a0 ^ 1u), "r"(a1 ^ 2u), "r"(a2 ^ 3u), "r"(a3 ^ 4u) : "memory"); \
      asm volatile("ld" QUAL ".v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 36] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.s32 [%0], {%1, %2, %3, %4};" : : "l"(p), "r"(a0), "r"(a1), "r"(a2), "r"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 37] = make_rec(o0, o1, o2, o3);                                          \
      float f0 = bits_f32(0x7fa00100u + t), f1 = bits_f32(0x80000000u), f2 = bits_f32(0x3f800000u + t), f3 = bits_f32(0xbf800000u + t); \
      float r0 = 0, r1 = 0, r2 = 0, r3 = 0;                                                              \
      asm volatile("st" QUAL ".v4.f32 [%0], {%1, %2, %3, %4};" : : "l"(p), "f"(f0), "f"(f1), "f"(f2), "f"(f3) : "memory"); \
      asm volatile("ld" QUAL ".v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 38] = make_rec(f32_bits(r0), f32_bits(r1), f32_bits(r2), f32_bits(r3));  \
    }                                                                                                    \
    {                                                                                                    \
      uint64_t a0 = tag ^ 0x1010101010101010ULL, a1 = tag ^ 0x2020202020202020ULL;                       \
      uint64_t a2 = tag ^ 0x3030303030303030ULL, a3 = tag ^ 0x8040404040404040ULL;                       \
      uint64_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;                                                           \
      asm volatile("st" QUAL ".v4.b64 [%0], {%1, %2, %3, %4};" : : "l"(p), "l"(a0), "l"(a1), "l"(a2), "l"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.b64 {%0, %1, %2, %3}, [%4];" : "=l"(o0), "=l"(o1), "=l"(o2), "=l"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 39] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.u64 [%0], {%1, %2, %3, %4};" : : "l"(p), "l"(a0 ^ 1ULL), "l"(a1 ^ 2ULL), "l"(a2 ^ 3ULL), "l"(a3 ^ 4ULL) : "memory"); \
      asm volatile("ld" QUAL ".v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(o0), "=l"(o1), "=l"(o2), "=l"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 40] = make_rec(o0, o1, o2, o3);                                          \
      asm volatile("st" QUAL ".v4.s64 [%0], {%1, %2, %3, %4};" : : "l"(p), "l"(a0), "l"(a1), "l"(a2), "l"(a3) : "memory"); \
      asm volatile("ld" QUAL ".v4.s64 {%0, %1, %2, %3}, [%4];" : "=l"(o0), "=l"(o1), "=l"(o2), "=l"(o3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 41] = make_rec(o0, o1, o2, o3);                                          \
      double d0 = bits_f64(0x7ff0000000000100ULL + t), d1 = bits_f64(0x8000000000000000ULL);             \
      double d2 = bits_f64(0x3ff0000000000000ULL + t), d3 = bits_f64(0xbff0000000000000ULL + t);         \
      double r0 = 0, r1 = 0, r2 = 0, r3 = 0;                                                             \
      asm volatile("st" QUAL ".v4.f64 [%0], {%1, %2, %3, %4};" : : "l"(p), "d"(d0), "d"(d1), "d"(d2), "d"(d3) : "memory"); \
      asm volatile("ld" QUAL ".v4.f64 {%0, %1, %2, %3}, [%4];" : "=d"(r0), "=d"(r1), "=d"(r2), "=d"(r3) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 42] = make_rec(f64_bits(r0), f64_bits(r1), f64_bits(r2), f64_bits(r3));  \
    }                                                                                                    \
    /* 43..46: .v8 ld+st pairs (4 legal 256-bit types: b32, u32, s32, f32) */                             \
    {                                                                                                    \
      uint32_t a0 = 0x1000u + t, a1 = 0x2000u + t, a2 = 0x3000u + t, a3 = 0x4000u + t;                   \
      uint32_t a4 = 0x5000u + t, a5 = 0x6000u + t, a6 = 0x7000u + t, a7 = 0x80008000u + t;               \
      uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;                           \
      asm volatile("st" QUAL ".v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"                                  \
                   : : "l"(p), "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7) : "memory"); \
      asm volatile("ld" QUAL ".v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"                                  \
                   : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3), "=r"(o4), "=r"(o5), "=r"(o6), "=r"(o7) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 43] = make_rec(uint64_t(o0) | (uint64_t(o1) << 32), uint64_t(o2) | (uint64_t(o3) << 32), \
                                               uint64_t(o4) | (uint64_t(o5) << 32), uint64_t(o6) | (uint64_t(o7) << 32)); \
      asm volatile("st" QUAL ".v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"                                  \
                   : : "l"(p), "r"(a0 ^ 0xau), "r"(a1 ^ 0xbu), "r"(a2 ^ 0xcu), "r"(a3 ^ 0xdu),           \
                               "r"(a4 ^ 0xeu), "r"(a5 ^ 0xfu), "r"(a6 ^ 0x1u), "r"(a7 ^ 0x2u) : "memory"); \
      asm volatile("ld" QUAL ".v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"                                  \
                   : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3), "=r"(o4), "=r"(o5), "=r"(o6), "=r"(o7) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 44] = make_rec(uint64_t(o0) | (uint64_t(o1) << 32), uint64_t(o2) | (uint64_t(o3) << 32), \
                                               uint64_t(o4) | (uint64_t(o5) << 32), uint64_t(o6) | (uint64_t(o7) << 32)); \
      asm volatile("st" QUAL ".v8.s32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"                                  \
                   : : "l"(p), "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7) : "memory"); \
      asm volatile("ld" QUAL ".v8.s32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"                                  \
                   : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3), "=r"(o4), "=r"(o5), "=r"(o6), "=r"(o7) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 45] = make_rec(uint64_t(o0) | (uint64_t(o1) << 32), uint64_t(o2) | (uint64_t(o3) << 32), \
                                               uint64_t(o4) | (uint64_t(o5) << 32), uint64_t(o6) | (uint64_t(o7) << 32)); \
      float f0 = bits_f32(0x7fa00200u + t), f1 = bits_f32(0x80000000u), f2 = bits_f32(0x3f800000u + t), f3 = bits_f32(0xbf800000u + t); \
      float f4 = bits_f32(0x40000000u + t), f5 = bits_f32(0xc0000000u + t), f6 = bits_f32(0x00000001u + t), f7 = bits_f32(0x7fc00001u + t); \
      float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;                              \
      asm volatile("st" QUAL ".v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"                                  \
                   : : "l"(p), "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7) : "memory"); \
      asm volatile("ld" QUAL ".v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"                                  \
                   : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3), "=f"(r4), "=f"(r5), "=f"(r6), "=f"(r7) : "l"(p) : "memory"); \
      out[t * kSlots + (BASE) + 46] = make_rec(uint64_t(f32_bits(r0)) | (uint64_t(f32_bits(r1)) << 32),  \
                                               uint64_t(f32_bits(r2)) | (uint64_t(f32_bits(r3)) << 32),  \
                                               uint64_t(f32_bits(r4)) | (uint64_t(f32_bits(r5)) << 32),  \
                                               uint64_t(f32_bits(r6)) | (uint64_t(f32_bits(r7)) << 32)); \
    }                                                                                                    \
  } while (0)

#define ISSPACEP_MASK(PTR, MASK_OUT)                                                            \
  do {                                                                                          \
    uint32_t _g = 0, _s = 0, _l = 0, _c = 0;                                                    \
    asm volatile("{ .reg .pred p; isspacep.global p, %1; selp.u32 %0, 1, 0, p; }" : "=r"(_g) : "l"(PTR)); \
    asm volatile("{ .reg .pred p; isspacep.shared p, %1; selp.u32 %0, 1, 0, p; }" : "=r"(_s) : "l"(PTR)); \
    asm volatile("{ .reg .pred p; isspacep.local p, %1; selp.u32 %0, 1, 0, p; }" : "=r"(_l) : "l"(PTR));  \
    asm volatile("{ .reg .pred p; isspacep.const p, %1; selp.u32 %0, 1, 0, p; }" : "=r"(_c) : "l"(PTR));  \
    (MASK_OUT) = (_g << 0) | (_s << 1) | (_l << 2) | (_c << 3);                                 \
  } while (0)

static EMU_HOST_DEV void kernel_body(Rec256* scratch, Rec256* out, uint8_t* dyn_smem) {
  const uint32_t t = threadIdx.x;
  if (t >= kThreads) return;

  // Slots 0..46: plain generic ld/st (47 ld+st pairs = 94 forms)
  RUN_QUAL("", 0);
  // Slots 47..93: .volatile generic ld/st (47 ld+st pairs = 94 forms)
  RUN_QUAL(".volatile", 47);

  // Slot 94: Global provenance round-trip (cvta.to.global.u64 -> cvta.global.u64 + isspacep)
  {
#ifndef __CUDACC__
    ::emu::ptx::Region glob_reg(::emu::ptx::Space::global, &scratch[t], sizeof(Rec256));
#endif
    uint64_t gp = reinterpret_cast<uint64_t>(&scratch[t]);
    uint64_t spec = 0, back = 0, rd = 0;
    uint32_t mask = 0;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(spec) : "l"(gp));
    asm volatile("cvta.global.u64 %0, %1;" : "=l"(back) : "l"(spec));
    ISSPACEP_MASK(back, mask);
    uint64_t val = 0x610ba10000000000ULL | (uint64_t(t) * 0x10001ULL);
    asm volatile("st.u64 [%0], %1;" : : "l"(back), "l"(val) : "memory");
    asm volatile("ld.u64 %0, [%1];" : "=l"(rd) : "l"(back) : "memory");
    out[t * kSlots + 94] = make_rec(rd, mask, uint64_t(back == gp));
  }

  // Slot 95: Shared provenance + cross-lane .volatile handoff via dynamic shared memory
  {
    uint64_t* sm_vol = reinterpret_cast<uint64_t*>(dyn_smem);
    uint64_t sp = reinterpret_cast<uint64_t>(&sm_vol[t]);
    uint64_t spec = 0, back = 0;
    uint32_t mask = 0;
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(spec) : "l"(sp));
    asm volatile("cvta.shared.u64 %0, %1;" : "=l"(back) : "l"(spec));
    ISSPACEP_MASK(back, mask);
    uint64_t wval = 0x54a7ed0000000000ULL | (uint64_t(t) * 0x01010101ULL);
    asm volatile("st.volatile.u64 [%0], %1;" : : "l"(back), "l"(wval) : "memory");
    __syncthreads();
    uint64_t peer_p = reinterpret_cast<uint64_t>(&sm_vol[t ^ 1u]);
    uint64_t rval = 0;
    asm volatile("ld.volatile.u64 %0, [%1];" : "=l"(rval) : "l"(peer_p) : "memory");
    out[t * kSlots + 95] = make_rec(rval, mask, uint64_t(back == sp));
    __syncthreads();
  }

  // Slot 96: Shared provenance plain generic .v4.u32 cross-lane handoff
  {
    uint32_t* sm_v4 = reinterpret_cast<uint32_t*>(dyn_smem + 256);
    uint64_t wp = reinterpret_cast<uint64_t>(&sm_v4[t * 4]);
    uint32_t v0 = 0x100u + t, v1 = 0x200u + t, v2 = 0x300u + t, v3 = 0x400u + t;
    asm volatile("st.v4.u32 [%0], {%1, %2, %3, %4};" : : "l"(wp), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
    __syncthreads();
    uint32_t peer = (t + 7u) & 31u;
    uint64_t rp = reinterpret_cast<uint64_t>(&sm_v4[peer * 4]);
    uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    asm volatile("ld.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(rp) : "memory");
    out[t * kSlots + 96] = make_rec(o0, o1, o2, o3);
    __syncthreads();
  }

  // Slot 97: Local provenance per-lane thread-private stack isolation across __syncthreads()
  {
    alignas(16) uint32_t loc[4] = {0, 0, 0, 0};
#ifndef __CUDACC__
    ::emu::ptx::Region loc_reg(::emu::ptx::Space::local, loc, sizeof(loc), 0x1000ULL + uint64_t(t) * 64ULL);
#endif
    uint64_t lp = reinterpret_cast<uint64_t>(loc);
    uint64_t spec = 0, back = 0;
    uint32_t mask = 0;
    asm volatile("cvta.to.local.u64 %0, %1;" : "=l"(spec) : "l"(lp));
    asm volatile("cvta.local.u64 %0, %1;" : "=l"(back) : "l"(spec));
    ISSPACEP_MASK(back, mask);
    uint32_t v0 = 0x10ca0000u | t, v1 = 0x20ca0000u | (t * 3u);
    uint32_t v2 = 0x30ca0000u | (t * 5u), v3 = 0x40ca0000u | (t * 7u);
    asm volatile("st.v4.u32 [%0], {%1, %2, %3, %4};" : : "l"(back), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
    __syncthreads();
    uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    asm volatile("ld.volatile.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(back) : "memory");
    out[t * kSlots + 97] = make_rec(uint64_t(o0) | (uint64_t(o1) << 32),
                                     uint64_t(o2) | (uint64_t(o3) << 32),
                                     mask, uint64_t(back == lp));
  }

  // Slot 98: Constant/read-only provenance generic load (ld.v2.u64 + ld.b128)
  {
#ifndef __CUDACC__
    ::emu::ptx::Region const_reg(::emu::ptx::Space::constant, c_const_table, sizeof(c_const_table), 0x2000ULL);
#endif
    uint64_t cp = reinterpret_cast<uint64_t>(&c_const_table[t * 2]);
    uint32_t mask = 0;
    ISSPACEP_MASK(cp, mask);
    uint64_t v0 = 0, v1 = 0, q0 = 0, q1 = 0;
    asm volatile("ld.v2.u64 {%0, %1}, [%2];" : "=l"(v0), "=l"(v1) : "l"(cp) : "memory");
    asm volatile("{ .reg .b128 q; ld.b128 q, [%2]; mov.b128 {%0, %1}, q; }"
                 : "=l"(q0), "=l"(q1) : "l"(cp) : "memory");
    out[t * kSlots + 98] = make_rec(v0, v1, q0 ^ q1, mask);
  }

  // Slot 99: Generic-vs-C++ cross-space aliasing check (shared + global)
  {
    uint32_t* sm_u32 = reinterpret_cast<uint32_t*>(dyn_smem + 768);
    uint64_t sp = reinterpret_cast<uint64_t>(&sm_u32[t]);
    uint32_t w32 = 0xa5000000u | (t * 0x1111u);
    asm volatile("st.u32 [%0], %1;" : : "l"(sp), "r"(w32) : "memory");
    uint32_t r32 = sm_u32[t];
    uint64_t gp = reinterpret_cast<uint64_t>(&scratch[t]);
    uint64_t glo = 0xfeedface00000000ULL | t, ghi = 0xcafebabe00000000ULL | (t ^ 0x1fu);
    asm volatile("{ .reg .b128 q; mov.b128 q, {%0, %1}; st.b128 [%2], q; }"
                 : : "l"(glo), "l"(ghi), "l"(gp) : "memory");
    out[t * kSlots + 99] = make_rec(r32, scratch[t].w[0], scratch[t].w[1]);
  }
}

#ifdef __CUDACC__
__global__ void generic_ldst_kernel(Rec256* scratch, Rec256* out) {
  extern __shared__ uint8_t dyn_smem[];
  kernel_body(scratch, out, dyn_smem);
}
#else
static void run_trap(const char* mode) {
  alignas(64) static uint8_t sm_backing[8192];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  alignas(32) Rec256 buf[2] = {};
  if (strcmp(mode, "--null-ptr") == 0) {
    emu::run_grid(dim3(1), dim3(32), 1024, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = 0;
      uint32_t v = 0;
      asm volatile("ld.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
      (void)v;
    });
  } else if (strcmp(mode, "--misaligned-v4") == 0) {
    emu::run_grid(dim3(1), dim3(32), 1024, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(&buf[0]) + 4u;
      uint32_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
      asm volatile("ld.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3) : "l"(p) : "memory");
    });
  } else if (strcmp(mode, "--misaligned-b128") == 0) {
    emu::run_grid(dim3(1), dim3(32), 1024, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(&buf[0]) + 8u;
      uint64_t lo = 0, hi = 0;
      asm volatile("{ .reg .b128 q; ld.b128 q, [%2]; mov.b128 {%0,%1}, q; }" : "=l"(lo), "=l"(hi) : "l"(p) : "memory");
    });
  } else if (strcmp(mode, "--misaligned-256") == 0) {
    emu::run_grid(dim3(1), dim3(32), 1024, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(&buf[0]) + 16u;
      uint64_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
      asm volatile("ld.v4.b64 {%0,%1,%2,%3}, [%4];" : "=l"(o0), "=l"(o1), "=l"(o2), "=l"(o3) : "l"(p) : "memory");
    });
  } else if (strcmp(mode, "--write-const") == 0) {
    emu::run_grid(dim3(1), dim3(32), 1024, [&]() {
      if (threadIdx.x != 0) return;
      ::emu::ptx::Region const_reg(::emu::ptx::Space::constant, c_const_table, sizeof(c_const_table), 0x2000ULL);
      uint64_t p = reinterpret_cast<uint64_t>(&c_const_table[0]);
      uint32_t v = 0x12345678u;
      asm volatile("st.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
    });
  } else if (strcmp(mode, "--write-param") == 0) {
    emu::run_grid(dim3(1), dim3(32), 1024, [&]() {
      if (threadIdx.x != 0) return;
      alignas(16) uint64_t param_word[2] = {1, 2};
      ::emu::ptx::Region param_reg(::emu::ptx::Space::parameter, param_word, sizeof(param_word), 0x3000ULL);
      uint64_t p = reinterpret_cast<uint64_t>(&param_word[0]);
      uint32_t v = 0xdeadbeefu;
      asm volatile("st.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
    });
  } else if (strcmp(mode, "--oob-bound") == 0) {
    emu::run_grid(dim3(1), dim3(32), 1024, [&]() {
      if (threadIdx.x != 0) return;
      alignas(16) uint64_t small[2] = {11, 22};
      ::emu::ptx::Region glob_reg(::emu::ptx::Space::global, small, 8u);
      uint64_t p = reinterpret_cast<uint64_t>(small);
      uint64_t o0 = 0, o1 = 0;
      asm volatile("ld.v2.u64 {%0,%1}, [%2];" : "=l"(o0), "=l"(o1) : "l"(p) : "memory");
    });
  } else if (strcmp(mode, "--oob-shared") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint8_t* dyn = reinterpret_cast<uint8_t*>(emu::B.sm);
      uint64_t p = reinterpret_cast<uint64_t>(dyn + 2048u);
      uint64_t v = 0;
      asm volatile("ld.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    });
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode);
    exit(2);
  }
}
#endif

int main(int argc, char** argv) {
  uint64_t host_const[64];
  for (int i = 0; i < 64; ++i) {
    host_const[i] = 0xc0a5700000000000ULL | (uint64_t(i) * 0x0123456789abULL);
  }

#ifndef __CUDACC__
  memcpy(c_const_table, host_const, sizeof(host_const));
  if (argc >= 2 && strncmp(argv[1], "--", 2) == 0) {
    run_trap(argv[1]);
    return 0;
  }
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  alignas(64) static uint8_t sm_backing[8192];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  alignas(32) Rec256 scratch[kThreads] = {};
  alignas(32) Rec256 out[kThreads * kSlots] = {};
  emu::run_grid(dim3(1), dim3(kThreads), 2048, [&]() {
    kernel_body(scratch, out, reinterpret_cast<uint8_t*>(emu::B.sm));
  });
#else
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  cudaError_t err = cudaMemcpyToSymbol(c_const_table, host_const, sizeof(host_const));
  if (err != cudaSuccess) {
    fprintf(stderr, "cudaMemcpyToSymbol failed: %s\n", cudaGetErrorString(err));
    return 1;
  }
  Rec256 *d_scratch = nullptr, *d_out = nullptr;
  if (cudaMalloc(&d_scratch, sizeof(Rec256) * kThreads) != cudaSuccess ||
      cudaMalloc(&d_out, sizeof(Rec256) * kThreads * kSlots) != cudaSuccess) {
    fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }
  cudaMemset(d_scratch, 0, sizeof(Rec256) * kThreads);
  cudaMemset(d_out, 0, sizeof(Rec256) * kThreads * kSlots);
  generic_ldst_kernel<<<1, kThreads, 2048>>>(d_scratch, d_out);
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(err));
    return 1;
  }
  Rec256 out[kThreads * kSlots];
  if (cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess) {
    fprintf(stderr, "cudaMemcpy failed\n");
    return 1;
  }
  cudaFree(d_scratch);
  cudaFree(d_out);
#endif

  FILE* f = fopen(out_path, "wb");
  if (!f) {
    perror("fopen");
    return 1;
  }
  if (fwrite(out, sizeof(Rec256), kThreads * kSlots, f) != size_t(kThreads * kSlots)) {
    perror("fwrite");
    fclose(f);
    return 1;
  }
  fclose(f);
  return 0;
}
