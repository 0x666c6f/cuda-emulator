// SPDX-License-Identifier: Apache-2.0
// Day-1 per-form non-aliased GB10 vs CPU emulator replay for PTX-LOCAL-LDST-01:
// Exercises all 156 ptxas sm_121a-accepted plain and .volatile local-memory
// scalar, .v2, .v4, and .b128 ld/st forms + per-lane stack isolation across __syncthreads().
// Output: 32 threads x (78 per-form pair Rec128 + 2 lane-isolation Rec128)
//       = 32 x 80 x 16 B = 40,960 bytes, zero hash folding.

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
static constexpr int SLOTS_PER_QUAL = 39;
static constexpr int ISO_SLOTS = 2;
static constexpr int SLOTS_PER_THREAD = 2 * SLOTS_PER_QUAL + ISO_SLOTS;  // 80

#ifdef __CUDACC__
#define HD __device__ __forceinline__
#define NOINLINE_HD __device__ __noinline__
#else
#define HD inline
#define NOINLINE_HD __attribute__((noinline))
#endif

struct Rec128 {
  uint64_t lo;
  uint64_t hi;
};

HD uint64_t seed_for(int gid, uint64_t tag) {
  uint64_t x = 0x10ca11d57ULL ^ (static_cast<uint64_t>(gid) * 0x9e3779b97f4a7c15ULL) ^ tag;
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

// Writes 39 dedicated, non-aliased 16-byte Rec128 slots at rec[0..38]
#define RUN_LOCAL_FAMILY(QUAL, LADDR, REC, SEED, TID) do {                                      \
  const uint64_t a64 = (LADDR);                                                                 \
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
    asm volatile("st" QUAL ".local.b8 [%0], %1;" :: "l"(a64), "h"(b8_in) : "memory");           \
    asm volatile("ld" QUAL ".local.b8 %0, [%1];" : "=h"(r_b8) : "l"(a64) : "memory");           \
    (REC)[idx++] = {uint64_t(r_b8), 0ULL};                                                      \
    asm volatile("st" QUAL ".local.u8 [%0], %1;" :: "l"(a64), "h"(s8_in) : "memory");           \
    asm volatile("ld" QUAL ".local.u8 %0, [%1];" : "=h"(r_u8) : "l"(a64) : "memory");           \
    (REC)[idx++] = {uint64_t(r_u8), 0ULL};                                                      \
    asm volatile("st" QUAL ".local.s8 [%0], %1;" :: "l"(a64), "h"(s8_in) : "memory");           \
    asm volatile("ld" QUAL ".local.s8 %0, [%1];" : "=r"(r_s8) : "l"(a64) : "memory");           \
    (REC)[idx++] = {uint64_t(r_s8), 0ULL};                                                      \
  }                                                                                             \
  /* 3..5: scalar b16, u16, s16 */                                                              \
  {                                                                                             \
    uint16_t r_b16 = 0, r_u16 = 0; uint32_t r_s16 = 0;                                          \
    asm volatile("st" QUAL ".local.b16 [%0], %1;" :: "l"(a64), "h"(u16_in) : "memory");         \
    asm volatile("ld" QUAL ".local.b16 %0, [%1];" : "=h"(r_b16) : "l"(a64) : "memory");         \
    (REC)[idx++] = {uint64_t(r_b16), 0ULL};                                                     \
    asm volatile("st" QUAL ".local.u16 [%0], %1;" :: "l"(a64), "h"(u16_in) : "memory");         \
    asm volatile("ld" QUAL ".local.u16 %0, [%1];" : "=h"(r_u16) : "l"(a64) : "memory");         \
    (REC)[idx++] = {uint64_t(r_u16), 0ULL};                                                     \
    asm volatile("st" QUAL ".local.s16 [%0], %1;" :: "l"(a64), "h"(u16_in) : "memory");         \
    asm volatile("ld" QUAL ".local.s16 %0, [%1];" : "=r"(r_s16) : "l"(a64) : "memory");         \
    (REC)[idx++] = {uint64_t(r_s16), 0ULL};                                                     \
  }                                                                                             \
  /* 6..9: scalar b32, u32, s32, f32 */                                                         \
  {                                                                                             \
    uint32_t r_b32 = 0, r_u32 = 0; uint64_t r_s32 = 0; float r_f32 = 0.0f;                      \
    asm volatile("st" QUAL ".local.b32 [%0], %1;" :: "l"(a64), "r"(u32_in) : "memory");         \
    asm volatile("ld" QUAL ".local.b32 %0, [%1];" : "=r"(r_b32) : "l"(a64) : "memory");         \
    (REC)[idx++] = {uint64_t(r_b32), 0ULL};                                                     \
    asm volatile("st" QUAL ".local.u32 [%0], %1;" :: "l"(a64), "r"(u32_in) : "memory");         \
    asm volatile("ld" QUAL ".local.u32 %0, [%1];" : "=r"(r_u32) : "l"(a64) : "memory");         \
    (REC)[idx++] = {uint64_t(r_u32), 0ULL};                                                     \
    asm volatile("st" QUAL ".local.s32 [%0], %1;" :: "l"(a64), "r"(u32_in) : "memory");         \
    asm volatile("ld" QUAL ".local.s32 %0, [%1];" : "=l"(r_s32) : "l"(a64) : "memory");         \
    (REC)[idx++] = {r_s32, 0ULL};                                                               \
    asm volatile("st" QUAL ".local.f32 [%0], %1;" :: "l"(a64), "f"(f32_in) : "memory");         \
    asm volatile("ld" QUAL ".local.f32 %0, [%1];" : "=f"(r_f32) : "l"(a64) : "memory");         \
    (REC)[idx++] = {uint64_t(f2u(r_f32)), 0ULL};                                                \
  }                                                                                             \
  /* 10..13: scalar b64, u64, s64, f64 */                                                       \
  {                                                                                             \
    uint64_t r_b64 = 0, r_u64 = 0, r_s64 = 0; double r_f64 = 0.0;                               \
    asm volatile("st" QUAL ".local.b64 [%0], %1;" :: "l"(a64), "l"(u64_in) : "memory");         \
    asm volatile("ld" QUAL ".local.b64 %0, [%1];" : "=l"(r_b64) : "l"(a64) : "memory");         \
    (REC)[idx++] = {r_b64, 0ULL};                                                               \
    asm volatile("st" QUAL ".local.u64 [%0], %1;" :: "l"(a64), "l"(u64_in) : "memory");         \
    asm volatile("ld" QUAL ".local.u64 %0, [%1];" : "=l"(r_u64) : "l"(a64) : "memory");         \
    (REC)[idx++] = {r_u64, 0ULL};                                                               \
    asm volatile("st" QUAL ".local.s64 [%0], %1;" :: "l"(a64), "l"(u64_in) : "memory");         \
    asm volatile("ld" QUAL ".local.s64 %0, [%1];" : "=l"(r_s64) : "l"(a64) : "memory");         \
    (REC)[idx++] = {r_s64, 0ULL};                                                               \
    asm volatile("st" QUAL ".local.f64 [%0], %1;" :: "l"(a64), "d"(f64_in) : "memory");         \
    asm volatile("ld" QUAL ".local.f64 %0, [%1];" : "=d"(r_f64) : "l"(a64) : "memory");         \
    (REC)[idx++] = {d2u(r_f64), 0ULL};                                                          \
  }                                                                                             \
  /* 14: scalar b128 */                                                                         \
  {                                                                                             \
    uint64_t lo_in = u64_in, hi_in = (u64_in ^ 0x0123456789abcdefULL);                          \
    uint64_t lo_out = 0, hi_out = 0;                                                            \
    asm volatile("{\n\t.reg .b128 q;\n\tmov.b128 q, {%1, %2};\n\tst" QUAL ".local.b128 [%0], q;\n\t}" :: "l"(a64), "l"(lo_in), "l"(hi_in) : "memory"); \
    asm volatile("{\n\t.reg .b128 q;\n\tld" QUAL ".local.b128 q, [%2];\n\tmov.b128 {%0, %1}, q;\n\t}" : "=l"(lo_out), "=l"(hi_out) : "l"(a64) : "memory"); \
    (REC)[idx++] = {lo_out, hi_out};                                                            \
  }                                                                                             \
  /* 15..28: .v2 (14 types) */                                                                  \
  {                                                                                             \
    uint16_t a0 = s8_in, a1 = uint16_t(b8_in ^ 0x55u), o0 = 0, o1 = 0;                          \
    uint32_t s0 = 0, s1 = 0;                                                                    \
    asm volatile("st" QUAL ".local.v2.b8 [%0], {%1, %2};" :: "l"(a64), "h"(a0), "h"(a1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.b8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL ".local.v2.u8 [%0], {%1, %2};" :: "l"(a64), "h"(a1), "h"(a0) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.u8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL ".local.v2.s8 [%0], {%1, %2};" :: "l"(a64), "h"(a0), "h"(a1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.s8 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    uint16_t h0 = u16_in, h1 = uint16_t(u16_in ^ 0x3333u);                                      \
    asm volatile("st" QUAL ".local.v2.b16 [%0], {%1, %2};" :: "l"(a64), "h"(h0), "h"(h1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.b16 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL ".local.v2.u16 [%0], {%1, %2};" :: "l"(a64), "h"(h1), "h"(h0) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.u16 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL ".local.v2.s16 [%0], {%1, %2};" :: "l"(a64), "h"(h0), "h"(h1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.s16 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    uint32_t w0 = u32_in, w1 = u32_in ^ 0x13579bdfu;                                            \
    asm volatile("st" QUAL ".local.v2.b32 [%0], {%1, %2};" :: "l"(a64), "r"(w0), "r"(w1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.b32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    asm volatile("st" QUAL ".local.v2.u32 [%0], {%1, %2};" :: "l"(a64), "r"(w1), "r"(w0) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.u32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    uint64_t l0 = 0, l1 = 0;                                                                    \
    asm volatile("st" QUAL ".local.v2.s32 [%0], {%1, %2};" :: "l"(a64), "r"(w0), "r"(w1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.s32 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    float f0 = f32_in, f1 = u2f(0xff800002u | uint32_t(TID)), fo0 = 0.0f, fo1 = 0.0f;           \
    asm volatile("st" QUAL ".local.v2.f32 [%0], {%1, %2};" :: "l"(a64), "f"(f0), "f"(f1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.f32 {%0, %1}, [%2];" : "=f"(fo0), "=f"(fo1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {uint64_t(f2u(fo0)), uint64_t(f2u(fo1))};                                    \
    uint64_t q0 = u64_in, q1 = u64_in ^ 0xfedcba9876543210ULL;                                  \
    asm volatile("st" QUAL ".local.v2.b64 [%0], {%1, %2};" :: "l"(a64), "l"(q0), "l"(q1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.b64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    asm volatile("st" QUAL ".local.v2.u64 [%0], {%1, %2};" :: "l"(a64), "l"(q1), "l"(q0) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.u64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    asm volatile("st" QUAL ".local.v2.s64 [%0], {%1, %2};" :: "l"(a64), "l"(q0), "l"(q1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.s64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    double d0 = f64_in, d1 = u2d(0xfff0000000000003ULL | uint64_t(TID)), do0 = 0.0, do1 = 0.0;  \
    asm volatile("st" QUAL ".local.v2.f64 [%0], {%1, %2};" :: "l"(a64), "d"(d0), "d"(d1) : "memory"); \
    asm volatile("ld" QUAL ".local.v2.f64 {%0, %1}, [%2];" : "=d"(do0), "=d"(do1) : "l"(a64) : "memory"); \
    (REC)[idx++] = {d2u(do0), d2u(do1)};                                                        \
  }                                                                                             \
  /* 29..38: .v4 (10 types) */                                                                  \
  {                                                                                             \
    uint16_t a0 = s8_in, a1 = uint16_t(s8_in ^ 0x11u), a2 = uint16_t(b8_in ^ 0x22u), a3 = uint16_t(b8_in ^ 0x7fu); \
    uint16_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;                                                    \
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;                                                    \
    asm volatile("st" QUAL ".local.v4.b8 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.b8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL ".local.v4.u8 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(a3), "h"(a2), "h"(a1), "h"(a0) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.u8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL ".local.v4.s8 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.s8 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    uint16_t h0 = u16_in, h1 = uint16_t(u16_in ^ 0x1111u), h2 = uint16_t(u16_in ^ 0x2222u), h3 = uint16_t(u16_in ^ 0x7777u); \
    asm volatile("st" QUAL ".local.v4.b16 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(h0), "h"(h1), "h"(h2), "h"(h3) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.b16 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL ".local.v4.u16 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(h3), "h"(h2), "h"(h1), "h"(h0) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.u16 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL ".local.v4.s16 [%0], {%1, %2, %3, %4};" :: "l"(a64), "h"(h0), "h"(h1), "h"(h2), "h"(h3) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.s16 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    uint32_t w0 = u32_in, w1 = u32_in ^ 0x11111111u, w2 = u32_in ^ 0x22222222u, w3 = u32_in ^ 0x77777777u; \
    asm volatile("st" QUAL ".local.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    asm volatile("st" QUAL ".local.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "r"(w3), "r"(w2), "r"(w1), "r"(w0) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    uint64_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;                                                    \
    asm volatile("st" QUAL ".local.v4.s32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.s32 {%0, %1, %2, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {l0 ^ (l1 >> 32), l2 ^ (l3 >> 32)};                                          \
    float f0 = f32_in, f1 = u2f(0x00000001u | uint32_t(TID)), f2 = u2f(0x80000000u), f3 = u2f(0xffc00007u | uint32_t(TID)); \
    float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;                                       \
    asm volatile("st" QUAL ".local.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a64), "f"(f0), "f"(f1), "f"(f2), "f"(f3) : "memory"); \
    asm volatile("ld" QUAL ".local.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(fo0), "=f"(fo1), "=f"(fo2), "=f"(fo3) : "l"(a64) : "memory"); \
    (REC)[idx++] = {(uint64_t(f2u(fo0)) << 32) | f2u(fo1), (uint64_t(f2u(fo2)) << 32) | f2u(fo3)}; \
  }                                                                                             \
} while (0)

NOINLINE_HD void run_plain_local(uint64_t laddr, Rec128* rec, uint64_t seed, int tid) {
  RUN_LOCAL_FAMILY("", laddr, rec, seed, tid);
}
NOINLINE_HD void run_vol_local(uint64_t laddr, Rec128* rec, uint64_t seed, int tid) {
  RUN_LOCAL_FAMILY(".volatile", laddr, rec, seed ^ 0x2222ULL, tid);
}

HD void eval_lane(Rec128* out) {
  const int tid = static_cast<int>(threadIdx.x);
  const uint64_t seed = seed_for(tid, 0x3003ULL);
  Rec128* my_rec = out + tid * SLOTS_PER_THREAD;

  alignas(16) uint8_t loc_buf[32] = {};
  uint64_t laddr = 0;
#ifdef __CUDACC__
  uint64_t gen_ptr = reinterpret_cast<uintptr_t>(loc_buf);
  asm volatile("cvta.to.local.u64 %0, %1;" : "=l"(laddr) : "l"(gen_ptr));
#else
  laddr = emu::to_local(loc_buf);
#endif

  run_plain_local(laddr, my_rec + 0 * SLOTS_PER_QUAL, seed, tid);
  run_vol_local(laddr, my_rec + 1 * SLOTS_PER_QUAL, seed, tid);

  // Per-lane local-memory isolation across __syncthreads() (each lane's private stack
  // must remain untouched while all other 31 lanes overwrite their own local buffers)
  const uint64_t tag0 = seed ^ 0xaa11000000000001ULL, tag1 = seed ^ 0xbb22000000000002ULL;
  uint64_t r0 = 0, r1 = 0;
  asm volatile("st.local.v2.u64 [%0], {%1, %2};" :: "l"(laddr), "l"(tag0), "l"(tag1) : "memory");
  __syncthreads();
  asm volatile("ld.local.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "l"(laddr) : "memory");
  my_rec[2 * SLOTS_PER_QUAL + 0] = {r0, r1};

  asm volatile("st.volatile.local.v2.u64 [%0], {%1, %2};" :: "l"(laddr), "l"(tag1), "l"(tag0) : "memory");
  __syncthreads();
  asm volatile("ld.volatile.local.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "l"(laddr) : "memory");
  my_rec[2 * SLOTS_PER_QUAL + 1] = {r0, r1};
}

#ifdef __CUDACC__
__global__ void eval_kernel(Rec128* out) {
  eval_lane(out);
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;

#ifndef __CUDACC__
  alignas(16) static uint8_t sh_guard[4096];
  emu::B.sm = sh_guard;
  emu::B.sm_cap = sizeof(sh_guard);
  if (std::strcmp(argv[1], "--non-local-global") == 0) {
    static uint64_t gbuf[4] = {};
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        uint64_t a = reinterpret_cast<uintptr_t>(gbuf), r = 0;
        asm volatile("ld.local.u64 %0, [%1];" : "=l"(r) : "l"(a) : "memory");
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned-v4") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        alignas(16) uint8_t lb[32] = {};
        uint64_t laddr = emu::to_local(lb);
        uint64_t bad = laddr + 4u;
        uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        asm volatile("ld.local.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(bad) : "memory");
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned-b128") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        alignas(16) uint8_t lb[32] = {};
        uint64_t laddr = emu::to_local(lb);
        uint64_t bad = laddr + 8u, lo = 0, hi = 0;
        asm volatile("{\n\t.reg .b128 q;\n\tld.volatile.local.b128 q, [%2];\n\tmov.b128 {%0, %1}, q;\n\t}"
                     : "=l"(lo), "=l"(hi) : "l"(bad) : "memory");
      }
    });
    return 0;
  }
#endif

  std::vector<Rec128> h_out(THREADS * SLOTS_PER_THREAD, Rec128{0, 0});

#ifdef __CUDACC__
  Rec128* d_out = nullptr;
  const size_t obytes = h_out.size() * sizeof(Rec128);
  if (cudaMalloc(&d_out, obytes) != cudaSuccess) return 3;
  eval_kernel<<<1, THREADS>>>(d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), d_out, obytes, cudaMemcpyDeviceToHost);
  cudaFree(d_out);
#else
  emu::run_grid(dim3(1), dim3(THREADS), 0, [&]() {
    eval_lane(h_out.data());
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(Rec128);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
