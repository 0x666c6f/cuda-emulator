// SPDX-License-Identifier: Apache-2.0
// Day-1 per-form non-aliased GB10 vs CPU emulator replay for PTX-GLOBAL-LDST-01:
// Exercises all 172 ptxas sm_121a-accepted plain and .volatile global-memory
// scalar, .v2, .v4, .b128, and Blackwell 256-bit .v4.{b64,u64,s64,f64} ld/st forms
// (171 new in GLOBAL_LDST + existing ld.global.u32 in LOADS).
// Output: 32 threads x (86 per-form pair Rec256 + 4 cross-lane handoff Rec256)
//       = 32 x 90 x 32 B = 92,160 bytes, zero hash folding.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef __CUDACC__
#include "emu/cuda_emu.h"
#include "emu/cuda_builtins.h"
#include "emu/ptx_inline.h"
#endif

static constexpr int THREADS = 32;
static constexpr int SLOTS_PER_QUAL = 43;  // 15 scalar + 14 .v2 + 14 .v4 (incl. 4x 256-bit)
static constexpr int HANDOFF_SLOTS = 4;
static constexpr int SLOTS_PER_THREAD = 2 * SLOTS_PER_QUAL + HANDOFF_SLOTS;  // 90

#ifdef __CUDACC__
#define HD __device__ __forceinline__
#define NOINLINE_HD __device__ __noinline__
#else
#define HD inline
#define NOINLINE_HD __attribute__((noinline))
#endif

struct alignas(32) Rec256 {
  uint64_t w0, w1, w2, w3;
};

HD uint64_t seed_for(int gid, uint64_t tag) {
  uint64_t x = 0x910ba11d57ULL ^ (static_cast<uint64_t>(gid) * 0x9e3779b97f4a7c15ULL) ^ tag;
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

HD uint32_t f2u(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }
HD float u2f(uint32_t u) { float v = 0.0f; std::memcpy(&v, &u, 4); return v; }
HD uint64_t d2u(double v) { uint64_t u = 0; std::memcpy(&u, &v, 8); return u; }
HD double u2d(uint64_t u) { double v = 0.0; std::memcpy(&v, &u, 8); return v; }

// Writes 43 dedicated, non-aliased 32-byte Rec256 slots at rec[0..42]
#define RUN_GLOBAL_FAMILY(QUAL, GADDR, REC, SEED, TID) do {                                     \
  const uint64_t a64 = (GADDR);                                                                 \
  const uint16_t b8_in = static_cast<uint16_t>((SEED) | 0x0080u);                               \
  const uint16_t s8_in = static_cast<uint16_t>(0x0080u | ((SEED) & 0x7fu));                     \
  const uint16_t u16_in = static_cast<uint16_t>(0x8001u ^ ((SEED) & 0xffffu));                  \
  const uint32_t u32_in = static_cast<uint32_t>(0x80000001u ^ static_cast<uint32_t>(SEED));     \
  const uint64_t u64_in = (SEED) ^ 0x8000000000000001ULL;                                       \
  const float f32_in = u2f(0x7f800001u | (static_cast<uint32_t>(TID) << 4));                    \
  const double f64_in = u2d(0x7ff0000000000001ULL | (static_cast<uint64_t>(TID) << 8));         \
  int idx = 0;                                                                                  \
  /* 0..2: scalar b8, u8, s8 */                                                                 \
  {                                                                                             \
    uint16_t r_b8 = 0, r_u8 = 0; uint32_t r_s8 = 0;                                             \
    asm volatile("st" QUAL ".global.b8 [%0], %1;" :: "l"(a64), "h"(b8_in) : "memory");          \
    asm volatile("ld" QUAL ".global.b8 %0, [%1];" : "=h"(r_b8) : "l"(a64) : "memory");          \
    (REC)[idx++] = {uint64_t(r_b8), 0ULL, 0ULL, 0ULL};                                          \
    asm volatile("st" QUAL ".global.u8 [%0], %1;" :: "l"(a64), "h"(s8_in) : "memory");          \
    asm volatile("ld" QUAL ".global.u8 %0, [%1];" : "=h"(r_u8) : "l"(a64) : "memory");          \
    (REC)[idx++] = {uint64_t(r_u8), 0ULL, 0ULL, 0ULL};                                          \
    asm volatile("st" QUAL ".global.s8 [%0], %1;" :: "l"(a64), "h"(s8_in) : "memory");          \
    asm volatile("ld" QUAL ".global.s8 %0, [%1];" : "=r"(r_s8) : "l"(a64) : "memory");          \
    (REC)[idx++] = {uint64_t(r_s8), 0ULL, 0ULL, 0ULL};                                          \
  }                                                                                             \
  /* 3..5: scalar b16, u16, s16 */                                                              \
  {                                                                                             \
    uint16_t r_b16 = 0, r_u16 = 0; uint32_t r_s16 = 0;                                          \
    asm volatile("st" QUAL ".global.b16 [%0], %1;" :: "l"(a64), "h"(u16_in) : "memory");        \
    asm volatile("ld" QUAL ".global.b16 %0, [%1];" : "=h"(r_b16) : "l"(a64) : "memory");        \
    (REC)[idx++] = {uint64_t(r_b16), 0ULL, 0ULL, 0ULL};                                         \
    asm volatile("st" QUAL ".global.u16 [%0], %1;" :: "l"(a64), "h"(u16_in) : "memory");        \
    asm volatile("ld" QUAL ".global.u16 %0, [%1];" : "=h"(r_u16) : "l"(a64) : "memory");        \
    (REC)[idx++] = {uint64_t(r_u16), 0ULL, 0ULL, 0ULL};                                         \
    asm volatile("st" QUAL ".global.s16 [%0], %1;" :: "l"(a64), "h"(u16_in) : "memory");        \
    asm volatile("ld" QUAL ".global.s16 %0, [%1];" : "=r"(r_s16) : "l"(a64) : "memory");        \
    (REC)[idx++] = {uint64_t(r_s16), 0ULL, 0ULL, 0ULL};                                         \
  }                                                                                             \
  /* 6..9: scalar b32, u32, s32, f32 */                                                         \
  {                                                                                             \
    uint32_t r_b32 = 0, r_u32 = 0; uint64_t r_s32 = 0; float r_f32 = 0.0f;                      \
    asm volatile("st" QUAL ".global.b32 [%0], %1;" :: "l"(a64), "r"(u32_in) : "memory");        \
    asm volatile("ld" QUAL ".global.b32 %0, [%1];" : "=r"(r_b32) : "l"(a64) : "memory");        \
    (REC)[idx++] = {uint64_t(r_b32), 0ULL, 0ULL, 0ULL};                                         \
    asm volatile("st" QUAL ".global.u32 [%0], %1;" :: "l"(a64), "r"(u32_in) : "memory");        \
    asm volatile("ld" QUAL ".global.u32 %0, [%1];" : "=r"(r_u32) : "l"(a64) : "memory");        \
    (REC)[idx++] = {uint64_t(r_u32), 0ULL, 0ULL, 0ULL};                                         \
    asm volatile("st" QUAL ".global.s32 [%0], %1;" :: "l"(a64), "r"(u32_in) : "memory");        \
    asm volatile("ld" QUAL ".global.s32 %0, [%1];" : "=l"(r_s32) : "l"(a64) : "memory");        \
    (REC)[idx++] = {r_s32, 0ULL, 0ULL, 0ULL};                                                   \
    asm volatile("st" QUAL ".global.f32 [%0], %1;" :: "l"(a64), "f"(f32_in) : "memory");        \
    asm volatile("ld" QUAL ".global.f32 %0, [%1];" : "=f"(r_f32) : "l"(a64) : "memory");        \
    (REC)[idx++] = {uint64_t(f2u(r_f32)), 0ULL, 0ULL, 0ULL};                                    \
  }                                                                                             \
  /* 10..13: scalar b64, u64, s64, f64 */                                                       \
  {                                                                                             \
    uint64_t r_b64 = 0, r_u64 = 0, r_s64 = 0; double r_f64 = 0.0;                               \
    asm volatile("st" QUAL ".global.b64 [%0], %1;" :: "l"(a64), "l"(u64_in) : "memory");        \
    asm volatile("ld" QUAL ".global.b64 %0, [%1];" : "=l"(r_b64) : "l"(a64) : "memory");        \
    (REC)[idx++] = {r_b64, 0ULL, 0ULL, 0ULL};                                                   \
    asm volatile("st" QUAL ".global.u64 [%0], %1;" :: "l"(a64), "l"(u64_in) : "memory");        \
    asm volatile("ld" QUAL ".global.u64 %0, [%1];" : "=l"(r_u64) : "l"(a64) : "memory");        \
    (REC)[idx++] = {r_u64, 0ULL, 0ULL, 0ULL};                                                   \
    asm volatile("st" QUAL ".global.s64 [%0], %1;" :: "l"(a64), "l"(u64_in) : "memory");        \
    asm volatile("ld" QUAL ".global.s64 %0, [%1];" : "=l"(r_s64) : "l"(a64) : "memory");        \
    (REC)[idx++] = {r_s64, 0ULL, 0ULL, 0ULL};                                                   \
    asm volatile("st" QUAL ".global.f64 [%0], %1;" :: "l"(a64), "d"(f64_in) : "memory");        \
    asm volatile("ld" QUAL ".global.f64 %0, [%1];" : "=d"(r_f64) : "l"(a64) : "memory");        \
    (REC)[idx++] = {d2u(r_f64), 0ULL, 0ULL, 0ULL};                                              \
  }                                                                                             \
  /* 14: scalar b128 */                                                                         \
  {                                                                                             \
    uint64_t lo_in = u64_in, hi_in = (u64_in ^ 0x0123456789abcdefULL);                          \
    uint64_t lo_out = 0, hi_out = 0;                                                            \
    asm volatile("{\n\t.reg .b128 q;\n\tmov.b128 q, {%1, %2};\n\tst" QUAL ".global.b128 [%0], q;\n\t}" :: "l"(a64), "l"(lo_in), "l"(hi_in) : "memory"); \
    asm volatile("{\n\t.reg .b128 q;\n\tld" QUAL ".global.b128 q, [%2];\n\tmov.b128 {%0, %1}, q;\n\t}" : "=l"(lo_out), "=l"(hi_out) : "l"(a64) : "memory"); \
    (REC)[idx++] = {lo_out, hi_out, 0ULL, 0ULL};                                                \
  }                                                                                             \
  /* 15..28: .v2 (14 types) */                                                                  \
  {                                                                                             \
    uint16_t a0 = s8_in, a1 = uint16_t(b8_in ^ 0x55u), o0 = 0, o1 = 0;                          \
    uint32_t s0 = 0, s1 = 0;                                                                    \
    asm volatile("st" QUAL ".global.v2.b8 [%0], {%1, %2};" :: "l"(a64), "h"(a0), "h"(a1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.b8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), 0ULL, 0ULL};                                    \
    asm volatile("st" QUAL ".global.v2.u8 [%0], {%1, %2};" :: "l"(a64), "h"(a1), "h"(a0) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.u8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), 0ULL, 0ULL};                                    \
    asm volatile("st" QUAL ".global.v2.s8 [%0], {%1, %2};" :: "l"(a64), "h"(a0), "h"(a1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.s8 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), 0ULL, 0ULL};                                    \
    uint16_t h0 = u16_in, h1 = uint16_t(u16_in ^ 0x3333u);                                      \
    asm volatile("st" QUAL ".global.v2.b16 [%0], {%1, %2};" :: "l"(a64), "h"(h0), "h"(h1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.b16 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), 0ULL, 0ULL};                                    \
    asm volatile("st" QUAL ".global.v2.u16 [%0], {%1, %2};" :: "l"(a64), "h"(h1), "h"(h0) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.u16 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), 0ULL, 0ULL};                                    \
    asm volatile("st" QUAL ".global.v2.s16 [%0], {%1, %2};" :: "l"(a64), "h"(h0), "h"(h1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.s16 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), 0ULL, 0ULL};                                    \
    uint32_t w0 = u32_in, w1 = u32_in ^ 0x13579bdfu;                                            \
    asm volatile("st" QUAL ".global.v2.b32 [%0], {%1, %2};" :: "l"(a64), "r"(w0), "r"(w1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.b32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), 0ULL, 0ULL};                                    \
    asm volatile("st" QUAL ".global.v2.u32 [%0], {%1, %2};" :: "l"(a64), "r"(w1), "r"(w0) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.u32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), 0ULL, 0ULL};                                    \
    uint64_t l0 = 0, l1 = 0;                                                                    \
    asm volatile("st" QUAL ".global.v2.s32 [%0], {%1, %2};" :: "l"(a64), "r"(w0), "r"(w1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.s32 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, 0ULL, 0ULL};                                                        \
    float f0 = f32_in, f1 = u2f(0xff800002u | uint32_t(TID)), fo0 = 0.0f, fo1 = 0.0f;           \
    asm volatile("st" QUAL ".global.v2.f32 [%0], {%1, %2};" :: "l"(a64), "f"(f0), "f"(f1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.f32 {%0, %1}, [%2];" : "=f"(fo0), "=f"(fo1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(f2u(fo0)), uint64_t(f2u(fo1)), 0ULL, 0ULL};                        \
    uint64_t q0 = u64_in, q1 = u64_in ^ 0xfedcba9876543210ULL;                                  \
    asm volatile("st" QUAL ".global.v2.b64 [%0], {%1, %2};" :: "l"(a64), "l"(q0), "l"(q1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.b64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, 0ULL, 0ULL};                                                        \
    asm volatile("st" QUAL ".global.v2.u64 [%0], {%1, %2};" :: "l"(a64), "l"(q1), "l"(q0) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.u64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, 0ULL, 0ULL};                                                        \
    asm volatile("st" QUAL ".global.v2.s64 [%0], {%1, %2};" :: "l"(a64), "l"(q0), "l"(q1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.s64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, 0ULL, 0ULL};                                                        \
    double d0 = f64_in, d1 = u2d(0xfff0000000000003ULL | uint64_t(TID)), do0 = 0.0, do1 = 0.0;  \
    asm volatile("st" QUAL ".global.v2.f64 [%0], {%1, %2};" :: "l"(a64), "d"(d0), "d"(d1) : "memory"); \
    asm volatile("ld" QUAL ".global.v2.f64 {%0, %1}, [%2];" : "=d"(do0), "=d"(do1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {d2u(do0), d2u(do1), 0ULL, 0ULL};                                            \
  }                                                                                             \
  /* 29..42: .v4 (14 types, including Blackwell 256-bit .v4.{b64,u64,s64,f64}!) */              \
  {                                                                                             \
    uint16_t a0 = s8_in, a1 = uint16_t(s8_in ^ 0x11u), a2 = uint16_t(b8_in ^ 0x22u), a3 = uint16_t(b8_in ^ 0x7fu); \
    uint16_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;                                                    \
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;                                                    \
    asm volatile("st" QUAL ".global.v4.b8 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.b8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), uint64_t(o2), uint64_t(o3)};                    \
    asm volatile("st" QUAL ".global.v4.u8 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(a3), "h"(a2), "h"(a1), "h"(a0) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.u8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), uint64_t(o2), uint64_t(o3)};                    \
    asm volatile("st" QUAL ".global.v4.s8 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.s8 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), uint64_t(s2), uint64_t(s3)};                    \
    uint16_t h0 = u16_in, h1 = uint16_t(u16_in ^ 0x1111u), h2 = uint16_t(u16_in ^ 0x2222u), h3 = uint16_t(u16_in ^ 0x7777u); \
    asm volatile("st" QUAL ".global.v4.b16 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(h0), "h"(h1), "h"(h2), "h"(h3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.b16 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), uint64_t(o2), uint64_t(o3)};                    \
    asm volatile("st" QUAL ".global.v4.u16 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(h3), "h"(h2), "h"(h1), "h"(h0) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.u16 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1), uint64_t(o2), uint64_t(o3)};                    \
    asm volatile("st" QUAL ".global.v4.s16 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(h0), "h"(h1), "h"(h2), "h"(h3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.s16 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), uint64_t(s2), uint64_t(s3)};                    \
    uint32_t w0 = u32_in, w1 = u32_in ^ 0x11111111u, w2 = u32_in ^ 0x22222222u, w3 = u32_in ^ 0x77777777u; \
    asm volatile("st" QUAL ".global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), uint64_t(s2), uint64_t(s3)};                    \
    asm volatile("st" QUAL ".global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "r"(w3), "r"(w2), "r"(w1), "r"(w0) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1), uint64_t(s2), uint64_t(s3)};                    \
    uint64_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;                                                    \
    asm volatile("st" QUAL ".global.v4.s32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.s32 {%0, %1, %2, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, l2, l3};                                                            \
    float f0 = f32_in, f1 = u2f(0x00000001u | uint32_t(TID)), f2 = u2f(0x80000000u), f3 = u2f(0xffc00007u | uint32_t(TID)); \
    float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;                                       \
    asm volatile("st" QUAL ".global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "f"(f0), "f"(f1), "f"(f2), "f"(f3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(fo0), "=f"(fo1), "=f"(fo2), "=f"(fo3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(f2u(fo0)), uint64_t(f2u(fo1)), uint64_t(f2u(fo2)), uint64_t(f2u(fo3))}; \
    /* Blackwell sm_121a 256-bit global loads/stores (.v4.{b64,u64,s64,f64}) */                 \
    uint64_t q0 = u64_in, q1 = u64_in ^ 0x1111111111111111ULL, q2 = u64_in ^ 0x2222222222222222ULL, q3 = u64_in ^ 0x7777777777777777ULL; \
    asm volatile("st" QUAL ".global.v4.b64 [%0], {%1, %2, %3, %4};" :: "l"(a64), "l"(q0), "l"(q1), "l"(q2), "l"(q3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.b64 {%0, %1, %2, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, l2, l3};                                                            \
    asm volatile("st" QUAL ".global.v4.u64 [%0], {%1, %2, %3, %4};" :: "l"(a64), "l"(q3), "l"(q2), "l"(q1), "l"(q0) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, l2, l3};                                                            \
    asm volatile("st" QUAL ".global.v4.s64 [%0], {%1, %2, %3, %4};" :: "l"(a64), "l"(q1), "l"(q3), "l"(q0), "l"(q2) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.s64 {%0, %1, %2, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1, l2, l3};                                                            \
    double d0 = f64_in, d1 = u2d(0xfff0000000000003ULL | uint64_t(TID)), d2 = u2d(0x8000000000000000ULL), d3 = u2d(0x0000000000000001ULL | uint64_t(TID)); \
    double do0 = 0.0, do1 = 0.0, do2 = 0.0, do3 = 0.0;                                          \
    asm volatile("st" QUAL ".global.v4.f64 [%0], {%1, %2, %3, %4};" :: "l"(a64), "d"(d0), "d"(d1), "d"(d2), "d"(d3) : "memory"); \
    asm volatile("ld" QUAL ".global.v4.f64 {%0, %1, %2, %3}, [%4];" : "=d"(do0), "=d"(do1), "=d"(do2), "=d"(do3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {d2u(do0), d2u(do1), d2u(do2), d2u(do3)};                                    \
  }                                                                                             \
} while (0)

NOINLINE_HD void run_plain_global(uint64_t gaddr, Rec256* rec, uint64_t seed, int tid) {
  RUN_GLOBAL_FAMILY("", gaddr, rec, seed, tid);
}
NOINLINE_HD void run_vol_global(uint64_t gaddr, Rec256* rec, uint64_t seed, int tid) {
  RUN_GLOBAL_FAMILY(".volatile", gaddr, rec, seed ^ 0x2222ULL, tid);
}

HD void eval_lane(Rec256* gl_scratch, Rec256* out) {
  const int tid = static_cast<int>(threadIdx.x);
  const uint64_t seed = seed_for(tid, 0x2002ULL);
  Rec256* my_rec = out + tid * SLOTS_PER_THREAD;

  const uint64_t my_g = reinterpret_cast<uintptr_t>(&gl_scratch[tid]);
  const uint64_t peer_g = reinterpret_cast<uintptr_t>(&gl_scratch[tid ^ 1]);

  run_plain_global(my_g, my_rec + 0 * SLOTS_PER_QUAL, seed, tid);
  run_vol_global(my_g, my_rec + 1 * SLOTS_PER_QUAL, seed, tid);

  // 4 dedicated cross-lane global handoff slots (86..89) across __syncthreads():
  Rec256* hrec = my_rec + 2 * SLOTS_PER_QUAL;
  const uint64_t p0 = seed ^ 0x11ULL, p1 = seed ^ 0x22ULL, p2 = seed ^ 0x33ULL, p3 = seed ^ 0x44ULL;
  uint64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;

  asm volatile("st.global.v4.u64 [%0], {%1, %2, %3, %4};" :: "l"(my_g), "l"(p0), "l"(p1), "l"(p2), "l"(p3) : "memory");
  __syncthreads();
  asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(peer_g) : "memory");
  hrec[0] = {r0, r1, r2, r3};
  __syncthreads();

  asm volatile("st.volatile.global.v4.u64 [%0], {%1, %2, %3, %4};" :: "l"(my_g), "l"(p3), "l"(p2), "l"(p1), "l"(p0) : "memory");
  __syncthreads();
  asm volatile("ld.volatile.global.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(peer_g) : "memory");
  hrec[1] = {r0, r1, r2, r3};
  __syncthreads();

  asm volatile("st.volatile.global.v2.u64 [%0], {%1, %2};" :: "l"(my_g), "l"(p1 ^ 0xaaULL), "l"(p2 ^ 0xbbULL) : "memory");
  __syncthreads();
  asm volatile("ld.volatile.global.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "l"(peer_g) : "memory");
  hrec[2] = {r0, r1, 0ULL, 0ULL};
  __syncthreads();

  asm volatile("{\n\t.reg .b128 q;\n\tmov.b128 q, {%1, %2};\n\tst.volatile.global.b128 [%0], q;\n\t}" :: "l"(my_g), "l"(p0 ^ 0xccULL), "l"(p3 ^ 0xddULL) : "memory");
  __syncthreads();
  asm volatile("{\n\t.reg .b128 q;\n\tld.volatile.global.b128 q, [%2];\n\tmov.b128 {%0, %1}, q;\n\t}" : "=l"(r0), "=l"(r1) : "l"(peer_g) : "memory");
  hrec[3] = {r0, r1, 0ULL, 0ULL};
}

#ifdef __CUDACC__
__global__ void eval_kernel(Rec256* gl_scratch, Rec256* out) {
  eval_lane(gl_scratch, out);
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;

#ifndef __CUDACC__
  alignas(16) static uint8_t sh_guard[4096];
  emu::B.sm = sh_guard;
  emu::B.sm_cap = sizeof(sh_guard);
  if (std::strcmp(argv[1], "--null-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        uint64_t a = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        asm volatile("ld.volatile.global.v4.u64 {%0, %1, %2, %3}, [%4];"
                     : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(a) : "memory");
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned-b128") == 0) {
    alignas(32) static uint64_t buf[8] = {};
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        uint64_t a = reinterpret_cast<uintptr_t>(buf) + 8u, lo = 0, hi = 0;
        asm volatile("{\n\t.reg .b128 q;\n\tld.global.b128 q, [%2];\n\tmov.b128 {%0, %1}, q;\n\t}"
                     : "=l"(lo), "=l"(hi) : "l"(a) : "memory");
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned-256bit") == 0) {
    alignas(32) static uint64_t buf[8] = {};
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        uint64_t a = reinterpret_cast<uintptr_t>(buf) + 16u, r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];"
                     : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(a) : "memory");
      }
    });
    return 0;
  }
#endif

  std::vector<Rec256> h_out(THREADS * SLOTS_PER_THREAD, Rec256{0, 0, 0, 0});

#ifdef __CUDACC__
  Rec256 *d_scratch = nullptr, *d_out = nullptr;
  const size_t sbytes = THREADS * sizeof(Rec256);
  const size_t obytes = h_out.size() * sizeof(Rec256);
  if (cudaMalloc(&d_scratch, sbytes) != cudaSuccess ||
      cudaMalloc(&d_out, obytes) != cudaSuccess) return 3;
  eval_kernel<<<1, THREADS>>>(d_scratch, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), d_out, obytes, cudaMemcpyDeviceToHost);
  cudaFree(d_scratch); cudaFree(d_out);
#else
  std::vector<Rec256> h_scratch(THREADS, Rec256{0, 0, 0, 0});
  emu::run_grid(dim3(1), dim3(THREADS), 0, [&]() {
    eval_lane(h_scratch.data(), h_out.data());
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(Rec256);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
