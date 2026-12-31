// SPDX-License-Identifier: Apache-2.0
// Non-aliased per-form GB10 & CPU differential verification for PTX-ATOM-GENERIC-CAS16-01:
// 44 plain generic atom/red forms + 50 16-bit cas.b16 forms (generic & global) = 94 forms,
// plus 8 contended/provenance/subword/CTA-ordering slots = 102 Rec128 slots/thread (52,224 B).

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EMU_HOST_DEV __device__
#else
#define CUDA_EMU_ATOMICS  // as nvcc.h has it: ordered generic cas.b16 lowers through the atomics
#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "cluster.h"
#include "ptx_traps.h"
#include "ptx_inline.h"
#define EMU_HOST_DEV
#endif

struct alignas(16) Rec128 {
  uint64_t lo;
  uint64_t hi;
};

static constexpr int kThreads = 32;
static constexpr int kSlots = 102;

static EMU_HOST_DEV inline uint64_t d2u(double d) {
  uint64_t u = 0;
  memcpy(&u, &d, 8);
  return u;
}

static EMU_HOST_DEV inline Rec128 make_rec(uint64_t lo, uint64_t hi) {
  Rec128 r;
  r.lo = lo;
  r.hi = hi;
  return r;
}

#define RUN_CAS16(SLOT, MNEMONIC)                                                             \
  do {                                                                                        \
    uint16_t* w = reinterpret_cast<uint16_t*>(&scratch[t]);                                   \
    w[0] = 0xbeefu;                                                                           \
    uint16_t init = uint16_t(0x1000u + (SLOT) * 7u + t);                                      \
    w[1] = init;                                                                              \
    w[2] = 0xcafeu;                                                                           \
    w[3] = 0xdeadu;                                                                           \
    uint16_t cmp = (t & 1u) ? uint16_t(init ^ 1u) : init;                                     \
    uint16_t val = uint16_t(0x5000u + (SLOT) * 3u + t);                                       \
    uint16_t old = 0;                                                                         \
    uint64_t p16 = reinterpret_cast<uint64_t>(&w[1]);                                         \
    asm volatile(MNEMONIC " %0, [%1], %2, %3;" : "=h"(old) : "l"(p16), "h"(cmp), "h"(val) : "memory"); \
    uint64_t packed = uint64_t(old) | (uint64_t(w[1]) << 16) |                                \
                      (uint64_t(w[0]) << 32) | (uint64_t(w[2]) << 48);                        \
    out[t * kSlots + (SLOT)] = make_rec(packed, uint64_t(w[3]));                              \
  } while (0)

struct GlobalShared {
  uint32_t g_add_u32;
  uint32_t pad0;
  double g_add_f64;
  uint16_t g_cas16_guard0;
  uint16_t g_cas16_cnt;
  uint16_t g_cas16_guard1;
  uint16_t pad1;
  uint16_t g_flags[kThreads];
  uint64_t g_payload[kThreads];
};

static EMU_HOST_DEV void kernel_body(Rec128* scratch, GlobalShared* gs, Rec128* out, uint8_t* dyn_smem) {
  const uint32_t t = threadIdx.x;
  if (t >= kThreads) return;
  uint64_t p = reinterpret_cast<uint64_t>(&scratch[t]);
  uint32_t* p32 = reinterpret_cast<uint32_t*>(&scratch[t]);
  uint64_t* p64 = reinterpret_cast<uint64_t*>(&scratch[t]);
  double* pf64 = reinterpret_cast<double*>(&scratch[t]);

  // Slots 0..23: 24 plain generic atom.* forms
  // 0: atom.add.u32
  {
    *p32 = 0xfffffff0u + t;
    uint32_t old = 0, v = 0x25u + t;
    asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 0] = make_rec(old, *p32);
  }
  // 1: atom.add.s32
  {
    *p32 = uint32_t(-100 + int32_t(t));
    uint32_t old = 0, v = uint32_t(37 - int32_t(t * 2));
    asm volatile("atom.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 1] = make_rec(old, *p32);
  }
  // 2: atom.add.u64
  {
    *p64 = 0xffffffffffffff00ULL + t;
    uint64_t old = 0, v = 0x1234ULL + t;
    asm volatile("atom.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 2] = make_rec(old, *p64);
  }
  // 3: atom.add.f64
  {
    *pf64 = -12.5 + double(t) * 0.25;
    double old = 0.0, v = 3.125 * double(t + 1);
    asm volatile("atom.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(v) : "memory");
    out[t * kSlots + 3] = make_rec(d2u(old), d2u(*pf64));
  }
  // 4..7: atom.min.{u32,s32,u64,s64}
  {
    *p32 = (t & 1u) ? 0x80000005u : 0x00000010u;
    uint32_t old = 0, v = 0x00000008u + t;
    asm volatile("atom.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 4] = make_rec(old, *p32);
  }
  {
    *p32 = (t & 1u) ? 0x80000005u : 0x00000010u;
    uint32_t old = 0, v = 0x00000008u + t;
    asm volatile("atom.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 5] = make_rec(old, *p32);
  }
  {
    *p64 = (t & 1u) ? 0x8000000000000005ULL : 0x0000000000000010ULL;
    uint64_t old = 0, v = 0x0000000000000008ULL + t;
    asm volatile("atom.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 6] = make_rec(old, *p64);
  }
  {
    *p64 = (t & 1u) ? 0x8000000000000005ULL : 0x0000000000000010ULL;
    uint64_t old = 0, v = 0x0000000000000008ULL + t;
    asm volatile("atom.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 7] = make_rec(old, *p64);
  }
  // 8..11: atom.max.{u32,s32,u64,s64}
  {
    *p32 = (t & 1u) ? 0x80000005u : 0x00000010u;
    uint32_t old = 0, v = 0x00000008u + t;
    asm volatile("atom.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 8] = make_rec(old, *p32);
  }
  {
    *p32 = (t & 1u) ? 0x80000005u : 0x00000010u;
    uint32_t old = 0, v = 0x00000008u + t;
    asm volatile("atom.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 9] = make_rec(old, *p32);
  }
  {
    *p64 = (t & 1u) ? 0x8000000000000005ULL : 0x0000000000000010ULL;
    uint64_t old = 0, v = 0x0000000000000008ULL + t;
    asm volatile("atom.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 10] = make_rec(old, *p64);
  }
  {
    *p64 = (t & 1u) ? 0x8000000000000005ULL : 0x0000000000000010ULL;
    uint64_t old = 0, v = 0x0000000000000008ULL + t;
    asm volatile("atom.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 11] = make_rec(old, *p64);
  }
  // 12..13: atom.inc.u32, atom.dec.u32 (wrap boundaries)
  {
    *p32 = (t % 5u);
    uint32_t old = 0, lim = 3u;
    asm volatile("atom.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(lim) : "memory");
    out[t * kSlots + 12] = make_rec(old, *p32);
  }
  {
    *p32 = (t % 5u);
    uint32_t old = 0, lim = 3u;
    asm volatile("atom.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(lim) : "memory");
    out[t * kSlots + 13] = make_rec(old, *p32);
  }
  // 14..19: atom.{and,or,xor}.{b32,b64}
  {
    *p32 = 0xf0f00f0fu ^ (t * 0x01010101u);
    uint32_t old = 0, v = 0x0ff0f00fu;
    asm volatile("atom.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 14] = make_rec(old, *p32);
  }
  {
    *p64 = 0xf0f00f0f12345678ULL ^ (uint64_t(t) << 24);
    uint64_t old = 0, v = 0x0ff0f00fffff00ffULL;
    asm volatile("atom.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 15] = make_rec(old, *p64);
  }
  {
    *p32 = 0x12340000u | t;
    uint32_t old = 0, v = 0x00005678u;
    asm volatile("atom.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 16] = make_rec(old, *p32);
  }
  {
    *p64 = 0x1234000000000000ULL | t;
    uint64_t old = 0, v = 0x000056789abcdef0ULL;
    asm volatile("atom.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 17] = make_rec(old, *p64);
  }
  {
    *p32 = 0xdeadbeefu ^ t;
    uint32_t old = 0, v = 0x55aa55aau;
    asm volatile("atom.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 18] = make_rec(old, *p32);
  }
  {
    *p64 = 0xdeadbeefcafebabeULL ^ t;
    uint64_t old = 0, v = 0x55aa55aa55aa55aaULL;
    asm volatile("atom.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 19] = make_rec(old, *p64);
  }
  // 20..21: atom.exch.{b32,b64}
  {
    *p32 = 0x11110000u | t;
    uint32_t old = 0, v = 0x22220000u | (t ^ 0x1fu);
    asm volatile("atom.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    out[t * kSlots + 20] = make_rec(old, *p32);
  }
  {
    *p64 = 0x1111222233330000ULL | t;
    uint64_t old = 0, v = 0x9999888877770000ULL | (t ^ 0x1fu);
    asm volatile("atom.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    out[t * kSlots + 21] = make_rec(old, *p64);
  }
  // 22..23: atom.cas.{b32,b64} (hit on even, miss on odd)
  {
    uint32_t init = 0x33330000u | t;
    *p32 = init;
    uint32_t old = 0, cmp = (t & 1u) ? (init ^ 1u) : init, val = 0x44440000u | t;
    asm volatile("atom.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(val) : "memory");
    out[t * kSlots + 22] = make_rec(old, *p32);
  }
  {
    uint64_t init = 0x3333444455550000ULL | t;
    *p64 = init;
    uint64_t old = 0, cmp = (t & 1u) ? (init ^ 1ULL) : init, val = 0x6666777788880000ULL | t;
    asm volatile("atom.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(p), "l"(cmp), "l"(val) : "memory");
    out[t * kSlots + 23] = make_rec(old, *p64);
  }

  // Slots 24..43: 20 plain generic red.* forms
  { *p32 = 100u + t; uint32_t init = *p32, v = 7u + t; asm volatile("red.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 24] = make_rec(init, *p32); }
  { *p32 = uint32_t(-50 + int32_t(t)); uint32_t init = *p32, v = uint32_t(-13); asm volatile("red.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 25] = make_rec(init, *p32); }
  { *p64 = 0x100000000ULL + t; uint64_t init = *p64, v = 0x200000001ULL; asm volatile("red.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 26] = make_rec(init, *p64); }
  { *pf64 = 2.5 + double(t); uint64_t init = d2u(*pf64); double v = -0.75 * double(t + 1); asm volatile("red.add.f64 [%0], %1;" :: "l"(p), "d"(v) : "memory"); out[t * kSlots + 27] = make_rec(init, d2u(*pf64)); }
  { *p32 = (t & 1u) ? 0x80000001u : 0x00000020u; uint32_t init = *p32, v = 0x10u; asm volatile("red.min.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 28] = make_rec(init, *p32); }
  { *p32 = (t & 1u) ? 0x80000001u : 0x00000020u; uint32_t init = *p32, v = 0x10u; asm volatile("red.min.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 29] = make_rec(init, *p32); }
  { *p64 = (t & 1u) ? 0x8000000000000001ULL : 0x20ULL; uint64_t init = *p64, v = 0x10ULL; asm volatile("red.min.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 30] = make_rec(init, *p64); }
  { *p64 = (t & 1u) ? 0x8000000000000001ULL : 0x20ULL; uint64_t init = *p64, v = 0x10ULL; asm volatile("red.min.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 31] = make_rec(init, *p64); }
  { *p32 = (t & 1u) ? 0x80000001u : 0x00000020u; uint32_t init = *p32, v = 0x10u; asm volatile("red.max.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 32] = make_rec(init, *p32); }
  { *p32 = (t & 1u) ? 0x80000001u : 0x00000020u; uint32_t init = *p32, v = 0x10u; asm volatile("red.max.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 33] = make_rec(init, *p32); }
  { *p64 = (t & 1u) ? 0x8000000000000001ULL : 0x20ULL; uint64_t init = *p64, v = 0x10ULL; asm volatile("red.max.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 34] = make_rec(init, *p64); }
  { *p64 = (t & 1u) ? 0x8000000000000001ULL : 0x20ULL; uint64_t init = *p64, v = 0x10ULL; asm volatile("red.max.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 35] = make_rec(init, *p64); }
  { *p32 = t % 6u; uint32_t init = *p32, lim = 4u; asm volatile("red.inc.u32 [%0], %1;" :: "l"(p), "r"(lim) : "memory"); out[t * kSlots + 36] = make_rec(init, *p32); }
  { *p32 = t % 6u; uint32_t init = *p32, lim = 4u; asm volatile("red.dec.u32 [%0], %1;" :: "l"(p), "r"(lim) : "memory"); out[t * kSlots + 37] = make_rec(init, *p32); }
  { *p32 = 0xff00ff00u | t; uint32_t init = *p32, v = 0x0f0f0f0fu; asm volatile("red.and.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 38] = make_rec(init, *p32); }
  { *p64 = 0xff00ff00ff00ff00ULL | t; uint64_t init = *p64, v = 0x0f0f0f0f0f0f0f0fULL; asm volatile("red.and.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 39] = make_rec(init, *p64); }
  { *p32 = 0x00ff0000u | t; uint32_t init = *p32, v = 0x000000ffu; asm volatile("red.or.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 40] = make_rec(init, *p32); }
  { *p64 = 0x00ff000000000000ULL | t; uint64_t init = *p64, v = 0x000000000000ff00ULL; asm volatile("red.or.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 41] = make_rec(init, *p64); }
  { *p32 = 0xaaaaaaaaU ^ t; uint32_t init = *p32, v = 0x33333333u; asm volatile("red.xor.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); out[t * kSlots + 42] = make_rec(init, *p32); }
  { *p64 = 0xaaaaaaaaaaaaaaaaULL ^ t; uint64_t init = *p64, v = 0x3333333333333333ULL; asm volatile("red.xor.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); out[t * kSlots + 43] = make_rec(init, *p64); }

  // Slots 44..68: 25 generic cas.b16 forms (with adjacent 16-bit subword isolation)
  RUN_CAS16(44, "atom.cas.b16");
  RUN_CAS16(45, "atom.relaxed.cta.cas.b16");
  RUN_CAS16(46, "atom.cas.relaxed.cta.b16");
  RUN_CAS16(47, "atom.relaxed.gpu.cas.b16");
  RUN_CAS16(48, "atom.cas.relaxed.gpu.b16");
  RUN_CAS16(49, "atom.relaxed.sys.cas.b16");
  RUN_CAS16(50, "atom.cas.relaxed.sys.b16");
  RUN_CAS16(51, "atom.acquire.cta.cas.b16");
  RUN_CAS16(52, "atom.cas.acquire.cta.b16");
  RUN_CAS16(53, "atom.acquire.gpu.cas.b16");
  RUN_CAS16(54, "atom.cas.acquire.gpu.b16");
  RUN_CAS16(55, "atom.acquire.sys.cas.b16");
  RUN_CAS16(56, "atom.cas.acquire.sys.b16");
  RUN_CAS16(57, "atom.release.cta.cas.b16");
  RUN_CAS16(58, "atom.cas.release.cta.b16");
  RUN_CAS16(59, "atom.release.gpu.cas.b16");
  RUN_CAS16(60, "atom.cas.release.gpu.b16");
  RUN_CAS16(61, "atom.release.sys.cas.b16");
  RUN_CAS16(62, "atom.cas.release.sys.b16");
  RUN_CAS16(63, "atom.acq_rel.cta.cas.b16");
  RUN_CAS16(64, "atom.cas.acq_rel.cta.b16");
  RUN_CAS16(65, "atom.acq_rel.gpu.cas.b16");
  RUN_CAS16(66, "atom.cas.acq_rel.gpu.b16");
  RUN_CAS16(67, "atom.acq_rel.sys.cas.b16");
  RUN_CAS16(68, "atom.cas.acq_rel.sys.b16");

  // Slots 69..93: 25 .global cas.b16 forms (with adjacent 16-bit subword isolation)
  RUN_CAS16(69, "atom.global.cas.b16");
  RUN_CAS16(70, "atom.relaxed.cta.global.cas.b16");
  RUN_CAS16(71, "atom.cas.relaxed.cta.global.b16");
  RUN_CAS16(72, "atom.relaxed.gpu.global.cas.b16");
  RUN_CAS16(73, "atom.cas.relaxed.gpu.global.b16");
  RUN_CAS16(74, "atom.relaxed.sys.global.cas.b16");
  RUN_CAS16(75, "atom.cas.relaxed.sys.global.b16");
  RUN_CAS16(76, "atom.acquire.cta.global.cas.b16");
  RUN_CAS16(77, "atom.cas.acquire.cta.global.b16");
  RUN_CAS16(78, "atom.acquire.gpu.global.cas.b16");
  RUN_CAS16(79, "atom.cas.acquire.gpu.global.b16");
  RUN_CAS16(80, "atom.acquire.sys.global.cas.b16");
  RUN_CAS16(81, "atom.cas.acquire.sys.global.b16");
  RUN_CAS16(82, "atom.release.cta.global.cas.b16");
  RUN_CAS16(83, "atom.cas.release.cta.global.b16");
  RUN_CAS16(84, "atom.release.gpu.global.cas.b16");
  RUN_CAS16(85, "atom.cas.release.gpu.global.b16");
  RUN_CAS16(86, "atom.release.sys.global.cas.b16");
  RUN_CAS16(87, "atom.cas.release.sys.global.b16");
  RUN_CAS16(88, "atom.acq_rel.cta.global.cas.b16");
  RUN_CAS16(89, "atom.cas.acq_rel.cta.global.b16");
  RUN_CAS16(90, "atom.acq_rel.gpu.global.cas.b16");
  RUN_CAS16(91, "atom.cas.acq_rel.gpu.global.b16");
  RUN_CAS16(92, "atom.acq_rel.sys.global.cas.b16");
  RUN_CAS16(93, "atom.cas.acq_rel.sys.global.b16");

  // Slot 94: Contended 32-lane global atom.add.u32 (sum 1..32 = 528)
  {
    uint64_t gp = reinterpret_cast<uint64_t>(&gs->g_add_u32);
    uint32_t old = 0, v = t + 1u;
    asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gp), "r"(v) : "memory");
    __syncthreads();
    out[t * kSlots + 94] = make_rec(gs->g_add_u32, 528u);
  }

  // Slot 95: Contended 32-lane shared atom.add.u32 via generic pointer
  {
    uint32_t* sm_cnt = reinterpret_cast<uint32_t*>(dyn_smem);
    if (t == 0) *sm_cnt = 0u;
    __syncthreads();
    uint64_t sp = reinterpret_cast<uint64_t>(sm_cnt);
    uint32_t old = 0, v = t + 1u;
    asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(sp), "r"(v) : "memory");
    __syncthreads();
    out[t * kSlots + 95] = make_rec(*sm_cnt, 528u);
  }

  // Slot 96: Contended 32-lane shared red.xor.b32 + red.or.b64 via generic pointers
  {
    uint32_t* sm_xor = reinterpret_cast<uint32_t*>(dyn_smem + 64);
    uint64_t* sm_or = reinterpret_cast<uint64_t*>(dyn_smem + 128);
    if (t == 0) {
      *sm_xor = 0x12345678u;
      *sm_or = 0ULL;
    }
    __syncthreads();
    uint64_t px = reinterpret_cast<uint64_t>(sm_xor);
    uint64_t po = reinterpret_cast<uint64_t>(sm_or);
    uint32_t xv = 1u << t;
    uint64_t ov = 1ULL << (t * 2u);
    asm volatile("red.xor.b32 [%0], %1;" :: "l"(px), "r"(xv) : "memory");
    asm volatile("red.or.b64 [%0], %1;" :: "l"(po), "l"(ov) : "memory");
    __syncthreads();
    out[t * kSlots + 96] = make_rec(*sm_xor, *sm_or);
  }

  // Slot 97: Contended 32-lane global atom.add.f64 (exact integer doubles sum 1..32 = 528.0)
  {
    uint64_t gp = reinterpret_cast<uint64_t>(&gs->g_add_f64);
    double old = 0.0, v = double(t + 1u);
    asm volatile("atom.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(gp), "d"(v) : "memory");
    __syncthreads();
    out[t * kSlots + 97] = make_rec(d2u(gs->g_add_f64), d2u(528.0));
  }

  // Slot 98: Contended 32-lane global atom.acq_rel.cta.cas.b16 CAS loop + adjacent guards
  {
    uint64_t gp = reinterpret_cast<uint64_t>(&gs->g_cas16_cnt);
    for (;;) {
      uint16_t cur = gs->g_cas16_cnt;
      uint16_t next = uint16_t(cur + 1u);
      uint16_t old = 0;
      asm volatile("atom.acq_rel.cta.cas.b16 %0, [%1], %2, %3;"
                   : "=h"(old) : "l"(gp), "h"(cur), "h"(next) : "memory");
      if (old == cur) break;
    }
    __syncthreads();
    uint64_t packed = uint64_t(gs->g_cas16_cnt) | (uint64_t(gs->g_cas16_guard0) << 16) |
                      (uint64_t(gs->g_cas16_guard1) << 32);
    out[t * kSlots + 98] = make_rec(packed, 32u);
  }

  // Slot 99: Contended 32-lane shared atom.cas.b32 CAS loop via generic pointer
  {
    uint32_t* sm_cas = reinterpret_cast<uint32_t*>(dyn_smem + 192);
    if (t == 0) *sm_cas = 0u;
    __syncthreads();
    uint64_t sp = reinterpret_cast<uint64_t>(sm_cas);
    for (;;) {
      uint32_t cur = *sm_cas;
      uint32_t next = cur + 1u;
      uint32_t old = 0;
      asm volatile("atom.cas.b32 %0, [%1], %2, %3;"
                   : "=r"(old) : "l"(sp), "r"(cur), "r"(next) : "memory");
      if (old == cur) break;
    }
    __syncthreads();
    out[t * kSlots + 99] = make_rec(*sm_cas, 32u);
  }

  // Slot 100: CTA release/acquire handoff with atom.release.cta.global.cas.b16 + atom.acquire.cta.global.cas.b16
  {
    gs->g_payload[t] = 0xfeed000000000000ULL | (uint64_t(t) * 0x10101ULL);
    uint16_t old_rel = 0, c0 = 0u, v1 = 1u;
    uint64_t my_flag = reinterpret_cast<uint64_t>(&gs->g_flags[t]);
    asm volatile("atom.release.cta.global.cas.b16 %0, [%1], %2, %3;"
                 : "=h"(old_rel) : "l"(my_flag), "h"(c0), "h"(v1) : "memory");
    __syncthreads();
    uint32_t peer = t ^ 1u;
    uint16_t old_acq = 0, c1 = 1u, v2 = 2u;
    uint64_t peer_flag = reinterpret_cast<uint64_t>(&gs->g_flags[peer]);
    asm volatile("atom.acquire.cta.global.cas.b16 %0, [%1], %2, %3;"
                 : "=h"(old_acq) : "l"(peer_flag), "h"(c1), "h"(v2) : "memory");
    out[t * kSlots + 100] = make_rec(gs->g_payload[peer], uint64_t(old_rel) | (uint64_t(old_acq) << 16));
  }

  // Slot 101: Contended 32-lane shared atom.min.s64 & atom.max.s64 via generic pointers
  {
    uint64_t* sm_min = reinterpret_cast<uint64_t*>(dyn_smem + 256);
    uint64_t* sm_max = reinterpret_cast<uint64_t*>(dyn_smem + 264);
    if (t == 0) {
      *sm_min = 0ULL;
      *sm_max = 0ULL;
    }
    __syncthreads();
    uint64_t pmin = reinterpret_cast<uint64_t>(sm_min);
    uint64_t pmax = reinterpret_cast<uint64_t>(sm_max);
    uint64_t sv_min = uint64_t(int64_t(-int32_t(t + 1)));
    uint64_t sv_max = uint64_t(int64_t(int32_t(t)));
    uint64_t o1 = 0, o2 = 0;
    asm volatile("atom.min.s64 %0, [%1], %2;" : "=l"(o1) : "l"(pmin), "l"(sv_min) : "memory");
    asm volatile("atom.max.s64 %0, [%1], %2;" : "=l"(o2) : "l"(pmax), "l"(sv_max) : "memory");
    __syncthreads();
    out[t * kSlots + 101] = make_rec(*sm_min, *sm_max);
  }
}

#ifdef __CUDACC__
__global__ void atom_generic_kernel(Rec128* scratch, GlobalShared* gs, Rec128* out) {
  extern __shared__ uint8_t dyn_smem[];
  kernel_body(scratch, gs, out, dyn_smem);
}
#else
static void run_trap(const char* mode) {
  alignas(64) static uint8_t sm_backing[8192];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  alignas(16) uint64_t word[2] = {0, 0};

  if (strcmp(mode, "--null-ptr") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = 0;
      uint32_t old = 0, v = 1u;
      asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    });
  } else if (strcmp(mode, "--misaligned-32") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(word) + 2u;
      uint32_t old = 0, v = 1u;
      asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    });
  } else if (strcmp(mode, "--misaligned-16") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(word) + 1u;
      uint16_t old = 0, c = 0u, v = 1u;
      asm volatile("atom.cas.b16 %0, [%1], %2, %3;" : "=h"(old) : "l"(p), "h"(c), "h"(v) : "memory");
    });
  } else if (strcmp(mode, "--atom-local") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      alignas(16) uint32_t loc[4] = {0};
      ::emu::ptx::Region loc_reg(::emu::ptx::Space::local, loc, sizeof(loc), 0x1000ULL);
      uint64_t p = reinterpret_cast<uint64_t>(loc);
      uint32_t old = 0, v = 1u;
      asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    });
  } else if (strcmp(mode, "--atom-const") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      ::emu::ptx::Region c_reg(::emu::ptx::Space::constant, word, sizeof(word), 0x2000ULL);
      uint64_t p = reinterpret_cast<uint64_t>(word);
      uint32_t old = 0, v = 1u;
      asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    });
  } else if (strcmp(mode, "--cas16-shared") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(emu::B.sm);
      uint16_t old = 0, c = 0u, v = 1u;
      asm volatile("atom.cas.b16 %0, [%1], %2, %3;" : "=h"(old) : "l"(p), "h"(c), "h"(v) : "memory");
    });
  } else if (strcmp(mode, "--oob-shared") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint8_t* dyn = reinterpret_cast<uint8_t*>(emu::B.sm);
      uint64_t p = reinterpret_cast<uint64_t>(dyn + 2048u);
      uint32_t old = 0, v = 1u;
      asm volatile("atom.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    });
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode);
    exit(2);
  }
}
#endif

int main(int argc, char** argv) {
  GlobalShared host_gs = {};
  host_gs.g_cas16_guard0 = 0xa55au;
  host_gs.g_cas16_cnt = 0u;
  host_gs.g_cas16_guard1 = 0x5aa5u;

#ifndef __CUDACC__
  if (argc >= 2 && strncmp(argv[1], "--", 2) == 0) {
    run_trap(argv[1]);
    return 0;
  }
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  alignas(64) static uint8_t sm_backing[8192];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  alignas(16) Rec128 scratch[kThreads] = {};
  alignas(16) Rec128 out[kThreads * kSlots] = {};
  emu::run_grid(dim3(1), dim3(kThreads), 2048, [&]() {
    kernel_body(scratch, &host_gs, out, reinterpret_cast<uint8_t*>(emu::B.sm));
  });
#else
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  Rec128 *d_scratch = nullptr, *d_out = nullptr;
  GlobalShared* d_gs = nullptr;
  if (cudaMalloc(&d_scratch, sizeof(Rec128) * kThreads) != cudaSuccess ||
      cudaMalloc(&d_gs, sizeof(GlobalShared)) != cudaSuccess ||
      cudaMalloc(&d_out, sizeof(Rec128) * kThreads * kSlots) != cudaSuccess) {
    fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }
  cudaMemset(d_scratch, 0, sizeof(Rec128) * kThreads);
  cudaMemcpy(d_gs, &host_gs, sizeof(GlobalShared), cudaMemcpyHostToDevice);
  cudaMemset(d_out, 0, sizeof(Rec128) * kThreads * kSlots);
  atom_generic_kernel<<<1, kThreads, 2048>>>(d_scratch, d_gs, d_out);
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
  cudaFree(d_scratch);
  cudaFree(d_gs);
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
