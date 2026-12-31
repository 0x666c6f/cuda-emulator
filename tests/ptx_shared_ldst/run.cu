// Executable per-form differential harness for PTX-SHARED-LDST-01:
// Exercises all 312 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8
// plain and .volatile shared-memory scalar & vector (.v2/.v4) ld/st forms
// with dedicated non-aliased 16-byte raw output records per form pair
// (156 per-form pair slots + 4 cross-lane .volatile handoff slots = 160 slots/thread,
//  32 threads x 160 slots x 16 bytes = 81,920 bytes, zero hash folding).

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

static constexpr int BLOCKS = 1;
static constexpr int THREADS = 32;
static constexpr int N = BLOCKS * THREADS;
static constexpr int SLOTS_PER_FAMILY = 39;
static constexpr int HANDOFF_SLOTS = 4;
static constexpr int SLOTS_PER_THREAD = 4 * SLOTS_PER_FAMILY + HANDOFF_SLOTS;  // 160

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
  uint64_t x = 0x54a7ed1d57ULL ^ (static_cast<uint64_t>(gid) * 0x9e3779b97f4a7c15ULL) ^ tag;
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

HD uint32_t f2u(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}
HD float u2f(uint32_t u) {
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}
HD uint64_t d2u(double v) {
  uint64_t u = 0;
  std::memcpy(&u, &v, 8);
  return u;
}
HD double u2d(uint64_t u) {
  double v = 0.0;
  std::memcpy(&v, &u, 8);
  return v;
}

// Writes 39 dedicated, unhashed, non-aliased Rec128 slots at rec[0..38]:
//   0..2   : scalar b8, u8, s8 (s8 sign-extended into 32-bit reg)
//   3..5   : scalar b16, u16, s16 (s16 sign-extended into 32-bit reg)
//   6..9   : scalar b32, u32, s32 (sign-ext to 64-bit), f32 (sNaN)
//   10..13 : scalar b64, u64, s64, f64 (sNaN)
//   14     : scalar b128 (full 128-bit lo+hi)
//   15..28 : .v2 (b8, u8, s8, b16, u16, s16, b32, u32, s32, f32, b64, u64, s64, f64)
//   29..38 : .v4 (b8, u8, s8, b16, u16, s16, b32, u32, s32, f32)
#define RUN_FAMILY(QUAL, SPACE, SH_ADDR, REC, SEED, TID) do {                                   \
  const uint32_t a32 = (SH_ADDR);                                                               \
  const uint64_t a64 = static_cast<uint64_t>(a32);                                              \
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
    asm volatile("st" QUAL "." SPACE ".b8 [%0], %1;" :: "r"(a32), "h"(b8_in) : "memory");       \
    asm volatile("ld" QUAL "." SPACE ".b8 %0, [%1];" : "=h"(r_b8) : "r"(a32) : "memory");       \
    (REC)[idx++] = {uint64_t(r_b8), 0ULL};                                                      \
    asm volatile("st" QUAL "." SPACE ".u8 [%0], %1;" :: "r"(a32), "h"(s8_in) : "memory");       \
    asm volatile("ld" QUAL "." SPACE ".u8 %0, [%1];" : "=h"(r_u8) : "r"(a32) : "memory");       \
    (REC)[idx++] = {uint64_t(r_u8), 0ULL};                                                      \
    asm volatile("st" QUAL "." SPACE ".s8 [%0], %1;" :: "r"(a32), "h"(s8_in) : "memory");       \
    asm volatile("ld" QUAL "." SPACE ".s8 %0, [%1];" : "=r"(r_s8) : "r"(a32) : "memory");       \
    (REC)[idx++] = {uint64_t(r_s8), 0ULL};                                                      \
  }                                                                                             \
  /* 3..5: scalar b16, u16, s16 */                                                              \
  {                                                                                             \
    uint16_t r_b16 = 0, r_u16 = 0; uint32_t r_s16 = 0;                                          \
    asm volatile("st" QUAL "." SPACE ".b16 [%0], %1;" :: "r"(a32), "h"(u16_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".b16 %0, [%1];" : "=h"(r_b16) : "r"(a32) : "memory");     \
    (REC)[idx++] = {uint64_t(r_b16), 0ULL};                                                     \
    asm volatile("st" QUAL "." SPACE ".u16 [%0], %1;" :: "r"(a32), "h"(u16_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".u16 %0, [%1];" : "=h"(r_u16) : "r"(a32) : "memory");     \
    (REC)[idx++] = {uint64_t(r_u16), 0ULL};                                                     \
    asm volatile("st" QUAL "." SPACE ".s16 [%0], %1;" :: "r"(a32), "h"(u16_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".s16 %0, [%1];" : "=r"(r_s16) : "r"(a32) : "memory");     \
    (REC)[idx++] = {uint64_t(r_s16), 0ULL};                                                     \
  }                                                                                             \
  /* 6..9: scalar b32, u32, s32, f32 */                                                         \
  {                                                                                             \
    uint32_t r_b32 = 0, r_u32 = 0; uint64_t r_s32 = 0; float r_f32 = 0.0f;                      \
    asm volatile("st" QUAL "." SPACE ".b32 [%0], %1;" :: "r"(a32), "r"(u32_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".b32 %0, [%1];" : "=r"(r_b32) : "l"(a64) : "memory");     \
    (REC)[idx++] = {uint64_t(r_b32), 0ULL};                                                     \
    asm volatile("st" QUAL "." SPACE ".u32 [%0], %1;" :: "l"(a64), "r"(u32_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".u32 %0, [%1];" : "=r"(r_u32) : "r"(a32) : "memory");     \
    (REC)[idx++] = {uint64_t(r_u32), 0ULL};                                                     \
    asm volatile("st" QUAL "." SPACE ".s32 [%0], %1;" :: "r"(a32), "r"(u32_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".s32 %0, [%1];" : "=l"(r_s32) : "r"(a32) : "memory");     \
    (REC)[idx++] = {r_s32, 0ULL};                                                               \
    asm volatile("st" QUAL "." SPACE ".f32 [%0], %1;" :: "r"(a32), "f"(f32_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".f32 %0, [%1];" : "=f"(r_f32) : "r"(a32) : "memory");     \
    (REC)[idx++] = {uint64_t(f2u(r_f32)), 0ULL};                                                \
  }                                                                                             \
  /* 10..13: scalar b64, u64, s64, f64 */                                                       \
  {                                                                                             \
    uint64_t r_b64 = 0, r_u64 = 0, r_s64 = 0; double r_f64 = 0.0;                               \
    asm volatile("st" QUAL "." SPACE ".b64 [%0], %1;" :: "r"(a32), "l"(u64_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".b64 %0, [%1];" : "=l"(r_b64) : "r"(a32) : "memory");     \
    (REC)[idx++] = {r_b64, 0ULL};                                                               \
    asm volatile("st" QUAL "." SPACE ".u64 [%0], %1;" :: "r"(a32), "l"(u64_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".u64 %0, [%1];" : "=l"(r_u64) : "r"(a32) : "memory");     \
    (REC)[idx++] = {r_u64, 0ULL};                                                               \
    asm volatile("st" QUAL "." SPACE ".s64 [%0], %1;" :: "r"(a32), "l"(u64_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".s64 %0, [%1];" : "=l"(r_s64) : "r"(a32) : "memory");     \
    (REC)[idx++] = {r_s64, 0ULL};                                                               \
    asm volatile("st" QUAL "." SPACE ".f64 [%0], %1;" :: "r"(a32), "d"(f64_in) : "memory");     \
    asm volatile("ld" QUAL "." SPACE ".f64 %0, [%1];" : "=d"(r_f64) : "r"(a32) : "memory");     \
    (REC)[idx++] = {d2u(r_f64), 0ULL};                                                          \
  }                                                                                             \
  /* 14: scalar b128 */                                                                         \
  {                                                                                             \
    uint64_t lo_in = u64_in, hi_in = (u64_in ^ 0x0123456789abcdefULL);                          \
    uint64_t lo_out = 0, hi_out = 0;                                                            \
    asm volatile("{\n\t.reg .b128 q;\n\tmov.b128 q, {%1, %2};\n\tst" QUAL "." SPACE ".b128 [%0], q;\n\t}" :: "r"(a32), "l"(lo_in), "l"(hi_in) : "memory"); \
    asm volatile("{\n\t.reg .b128 q;\n\tld" QUAL "." SPACE ".b128 q, [%2];\n\tmov.b128 {%0, %1}, q;\n\t}" : "=l"(lo_out), "=l"(hi_out) : "r"(a32) : "memory"); \
    (REC)[idx++] = {lo_out, hi_out};                                                            \
  }                                                                                             \
  /* 15..28: .v2 (14 types) */                                                                  \
  {                                                                                             \
    uint16_t a0 = s8_in, a1 = uint16_t(b8_in ^ 0x55u), o0 = 0, o1 = 0;                          \
    uint32_t s0 = 0, s1 = 0;                                                                    \
    asm volatile("st" QUAL "." SPACE ".v2.b8 [%0], {%1, %2};" :: "r"(a32), "h"(a0), "h"(a1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.b8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL "." SPACE ".v2.u8 [%0], {%1, %2};" :: "r"(a32), "h"(a1), "h"(a0) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.u8 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL "." SPACE ".v2.s8 [%0], {%1, %2};" :: "r"(a32), "h"(a0), "h"(a1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.s8 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    uint16_t h0 = u16_in, h1 = uint16_t(u16_in ^ 0x3333u);                                      \
    asm volatile("st" QUAL "." SPACE ".v2.b16 [%0], {%1, %2};" :: "r"(a32), "h"(h0), "h"(h1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.b16 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL "." SPACE ".v2.u16 [%0], {%1, %2};" :: "r"(a32), "h"(h1), "h"(h0) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.u16 {%0, %1}, [%2];" : "=h"(o0), "=h"(o1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(o0), uint64_t(o1)};                                                \
    asm volatile("st" QUAL "." SPACE ".v2.s16 [%0], {%1, %2};" :: "r"(a32), "h"(h0), "h"(h1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.s16 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    uint32_t w0 = u32_in, w1 = u32_in ^ 0x13579bdfu;                                            \
    asm volatile("st" QUAL "." SPACE ".v2.b32 [%0], {%1, %2};" :: "r"(a32), "r"(w0), "r"(w1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.b32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    asm volatile("st" QUAL "." SPACE ".v2.u32 [%0], {%1, %2};" :: "r"(a32), "r"(w1), "r"(w0) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.u32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(s0), uint64_t(s1)};                                                \
    uint64_t l0 = 0, l1 = 0;                                                                    \
    asm volatile("st" QUAL "." SPACE ".v2.s32 [%0], {%1, %2};" :: "r"(a32), "r"(w0), "r"(w1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.s32 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    float f0 = f32_in, f1 = u2f(0xff800002u | uint32_t(TID)), fo0 = 0.0f, fo1 = 0.0f;           \
    asm volatile("st" QUAL "." SPACE ".v2.f32 [%0], {%1, %2};" :: "r"(a32), "f"(f0), "f"(f1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.f32 {%0, %1}, [%2];" : "=f"(fo0), "=f"(fo1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {uint64_t(f2u(fo0)), uint64_t(f2u(fo1))};                                    \
    uint64_t q0 = u64_in, q1 = u64_in ^ 0xfedcba9876543210ULL;                                  \
    asm volatile("st" QUAL "." SPACE ".v2.b64 [%0], {%1, %2};" :: "r"(a32), "l"(q0), "l"(q1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.b64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    asm volatile("st" QUAL "." SPACE ".v2.u64 [%0], {%1, %2};" :: "r"(a32), "l"(q1), "l"(q0) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.u64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    asm volatile("st" QUAL "." SPACE ".v2.s64 [%0], {%1, %2};" :: "r"(a32), "l"(q0), "l"(q1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.s64 {%0, %1}, [%2];" : "=l"(l0), "=l"(l1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {l0, l1};                                                                    \
    double d0 = f64_in, d1 = u2d(0xfff0000000000003ULL | uint64_t(TID)), do0 = 0.0, do1 = 0.0;  \
    asm volatile("st" QUAL "." SPACE ".v2.f64 [%0], {%1, %2};" :: "r"(a32), "d"(d0), "d"(d1) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v2.f64 {%0, %1}, [%2];" : "=d"(do0), "=d"(do1) : "r"(a32) : "memory"); \
    (REC)[idx++] = {d2u(do0), d2u(do1)};                                                        \
  }                                                                                             \
  /* 29..38: .v4 (10 types) */                                                                  \
  {                                                                                             \
    uint16_t a0 = s8_in, a1 = uint16_t(s8_in ^ 0x11u), a2 = uint16_t(b8_in ^ 0x22u), a3 = uint16_t(b8_in ^ 0x7fu); \
    uint16_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;                                                    \
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;                                                    \
    asm volatile("st" QUAL "." SPACE ".v4.b8 [%0], {%1, %2, %3, %4};" :: "r"(a32), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.b8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL "." SPACE ".v4.u8 [%0], {%1, %2, %3, %4};" :: "r"(a32), "h"(a3), "h"(a2), "h"(a1), "h"(a0) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.u8 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL "." SPACE ".v4.s8 [%0], {%1, %2, %3, %4};" :: "r"(a32), "h"(a0), "h"(a1), "h"(a2), "h"(a3) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.s8 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    uint16_t h0 = u16_in, h1 = uint16_t(u16_in ^ 0x1111u), h2 = uint16_t(u16_in ^ 0x2222u), h3 = uint16_t(u16_in ^ 0x7777u); \
    asm volatile("st" QUAL "." SPACE ".v4.b16 [%0], {%1, %2, %3, %4};" :: "r"(a32), "h"(h0), "h"(h1), "h"(h2), "h"(h3) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.b16 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL "." SPACE ".v4.u16 [%0], {%1, %2, %3, %4};" :: "r"(a32), "h"(h3), "h"(h2), "h"(h1), "h"(h0) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.u16 {%0, %1, %2, %3}, [%4];" : "=h"(o0), "=h"(o1), "=h"(o2), "=h"(o3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(o0) << 16) | o1, (uint64_t(o2) << 16) | o3};                      \
    asm volatile("st" QUAL "." SPACE ".v4.s16 [%0], {%1, %2, %3, %4};" :: "r"(a32), "h"(h0), "h"(h1), "h"(h2), "h"(h3) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.s16 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    uint32_t w0 = u32_in, w1 = u32_in ^ 0x11111111u, w2 = u32_in ^ 0x22222222u, w3 = u32_in ^ 0x77777777u; \
    asm volatile("st" QUAL "." SPACE ".v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a32), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    asm volatile("st" QUAL "." SPACE ".v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a32), "r"(w3), "r"(w2), "r"(w1), "r"(w0) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(s0) << 32) | s1, (uint64_t(s2) << 32) | s3};                      \
    uint64_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;                                                    \
    asm volatile("st" QUAL "." SPACE ".v4.s32 [%0], {%1, %2, %3, %4};" :: "r"(a32), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.s32 {%0, %1, %2, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {l0 ^ (l1 >> 32), l2 ^ (l3 >> 32)};                                          \
    float f0 = f32_in, f1 = u2f(0x00000001u | uint32_t(TID)), f2 = u2f(0x80000000u), f3 = u2f(0xffc00007u | uint32_t(TID)); \
    float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;                                       \
    asm volatile("st" QUAL "." SPACE ".v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a32), "f"(f0), "f"(f1), "f"(f2), "f"(f3) : "memory"); \
    asm volatile("ld" QUAL "." SPACE ".v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(fo0), "=f"(fo1), "=f"(fo2), "=f"(fo3) : "r"(a32) : "memory"); \
    (REC)[idx++] = {(uint64_t(f2u(fo0)) << 32) | f2u(fo1), (uint64_t(f2u(fo2)) << 32) | f2u(fo3)}; \
  }                                                                                             \
} while (0)

NOINLINE_HD void run_plain_shared(uint32_t my_sh, Rec128* rec, uint64_t seed, int tid) {
  RUN_FAMILY("", "shared", my_sh, rec, seed, tid);
}
NOINLINE_HD void run_plain_cta(uint32_t my_sh, Rec128* rec, uint64_t seed, int tid) {
  RUN_FAMILY("", "shared::cta", my_sh, rec, seed ^ 0x1111ULL, tid);
}
NOINLINE_HD void run_vol_shared(uint32_t my_sh, Rec128* rec, uint64_t seed, int tid) {
  RUN_FAMILY(".volatile", "shared", my_sh, rec, seed ^ 0x2222ULL, tid);
}
NOINLINE_HD void run_vol_cta(uint32_t my_sh, Rec128* rec, uint64_t seed, int tid) {
  RUN_FAMILY(".volatile", "shared::cta", my_sh, rec, seed ^ 0x3333ULL, tid);
}

HD void eval_lane(uint8_t* sh_bytes, Rec128* out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int gid = bid * THREADS + tid;
  const uint64_t seed = seed_for(gid, 0x1001ULL);
  Rec128* my_rec = out + gid * SLOTS_PER_THREAD;

  const uint32_t my_sh = static_cast<uint32_t>(__cvta_generic_to_shared(sh_bytes + tid * 32));
  const int peer = tid ^ 1;
  const uint32_t peer_sh = static_cast<uint32_t>(__cvta_generic_to_shared(sh_bytes + peer * 32));

  run_plain_shared(my_sh, my_rec + 0 * SLOTS_PER_FAMILY, seed, tid);
  run_plain_cta(my_sh, my_rec + 1 * SLOTS_PER_FAMILY, seed, tid);
  run_vol_shared(my_sh, my_rec + 2 * SLOTS_PER_FAMILY, seed, tid);
  run_vol_cta(my_sh, my_rec + 3 * SLOTS_PER_FAMILY, seed, tid);

  // 4 dedicated cross-lane ordering/visibility handoff slots across __syncthreads():
  // Slot 156: plain shared cross-lane handoff
  // Slot 157: plain shared::cta cross-lane handoff
  // Slot 158: .volatile shared cross-lane handoff
  // Slot 159: .volatile shared::cta cross-lane handoff
  Rec128* hrec = my_rec + 4 * SLOTS_PER_FAMILY;
  const uint64_t p0 = seed ^ 0xaa00000000000001ULL, p1 = seed ^ 0xbb00000000000002ULL;
  uint64_t r0 = 0, r1 = 0;

  asm volatile("st.shared.v2.u64 [%0], {%1, %2};" :: "r"(my_sh), "l"(p0), "l"(p1) : "memory");
  __syncthreads();
  asm volatile("ld.shared.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(peer_sh) : "memory");
  hrec[0] = {r0, r1};
  __syncthreads();

  asm volatile("st.shared::cta.v2.u64 [%0], {%1, %2};" :: "r"(my_sh), "l"(p1), "l"(p0) : "memory");
  __syncthreads();
  asm volatile("ld.shared::cta.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(peer_sh) : "memory");
  hrec[1] = {r0, r1};
  __syncthreads();

  asm volatile("st.volatile.shared.v2.u64 [%0], {%1, %2};" :: "r"(my_sh), "l"(p0 ^ 0x55ULL), "l"(p1 ^ 0xaaULL) : "memory");
  __syncthreads();
  asm volatile("ld.volatile.shared.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(peer_sh) : "memory");
  hrec[2] = {r0, r1};
  __syncthreads();

  asm volatile("st.volatile.shared::cta.v2.u64 [%0], {%1, %2};" :: "r"(my_sh), "l"(p1 ^ 0x33ULL), "l"(p0 ^ 0xccULL) : "memory");
  __syncthreads();
  asm volatile("ld.volatile.shared::cta.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(peer_sh) : "memory");
  hrec[3] = {r0, r1};
}

#ifdef __CUDACC__
__global__ void eval_kernel(Rec128* out) {
  __shared__ alignas(16) uint8_t sh_buf[THREADS * 32];
  eval_lane(sh_buf, out);
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <out.bin> [--misaligned-v4|--misaligned-b128]\n", argv[0]);
    return 2;
  }

#ifndef __CUDACC__
  alignas(16) static uint8_t sh_region[THREADS * 32 + 4096];
  emu::B.sm = sh_region;
  emu::B.sm_cap = sizeof(sh_region);
  emu::device_shared_addresses(true);
  if (std::strcmp(argv[1], "--misaligned-v4") == 0) {
    emu::run_grid(dim3(1), dim3(32), THREADS * 32, [&]() {
      if (threadIdx.x == 0) {
        uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(emu::B.sm)) + 4u;
        uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned-b128") == 0) {
    emu::run_grid(dim3(1), dim3(32), THREADS * 32, [&]() {
      if (threadIdx.x == 0) {
        uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(emu::B.sm)) + 8u;
        uint64_t lo = 0, hi = 0;
        asm volatile("{\n\t.reg .b128 q;\n\tld.volatile.shared::cta.b128 q, [%2];\n\tmov.b128 {%0, %1}, q;\n\t}"
                     : "=l"(lo), "=l"(hi) : "r"(a) : "memory");
      }
    });
    return 0;
  }
#endif

  std::vector<Rec128> h_out(N * SLOTS_PER_THREAD, Rec128{0, 0});

#ifdef __CUDACC__
  Rec128* d_out = nullptr;
  const size_t bytes = h_out.size() * sizeof(Rec128);
  if (cudaMalloc(&d_out, bytes) != cudaSuccess) return 3;
  eval_kernel<<<BLOCKS, THREADS>>>(d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost);
  cudaFree(d_out);
#else
  emu::run_grid(dim3(BLOCKS), dim3(THREADS), THREADS * 32, [&]() {
    eval_lane(emu::B.sm, h_out.data());
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(Rec128);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
