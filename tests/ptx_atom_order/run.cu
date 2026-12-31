// SPDX-License-Identifier: Apache-2.0
// Day-1 per-form non-aliased GB10 vs CPU emulator replay for all 1,170 sm_121a
// PTX ISA 9.5 Section 9.7.12 memory-ordered/scoped integer scalar atom (828) & red (342) forms
// + 12 dedicated cross-lane ordering & 32-lane contended reduction/CAS-loop slots.
// Output: 16 lanes x 1,170 Rec128 (299,520 B) + 12 Rec128 (192 B) = 299,712 B, zero hash folding.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EMU_HD __host__ __device__
#define EMU_DEV __device__
#define EMU_NOINLINE __device__ __noinline__
#else
#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "ptx_inline.h"
#define EMU_HD
#define EMU_DEV
#define EMU_NOINLINE __attribute__((noinline))
#endif

struct Rec128 {
  uint64_t old_val;
  uint64_t new_val;
};

static constexpr int THREADS = 32;
static constexpr int RECORD_LANES = 16;
static constexpr int FORMS = 1170;
static constexpr int CONTENDED = 12;
static constexpr int TOTAL_RECS = RECORD_LANES * FORMS + CONTENDED;  // 18,732 recs = 299,712 bytes

EMU_HD uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

EMU_NOINLINE void eval_relaxed_cta(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 0ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.global.add.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.global.add.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[4] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.global.add.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.global.min.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.global.min.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.global.min.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[12] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.global.min.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.global.max.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.global.max.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.global.max.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.global.max.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.cta.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.cta.global.inc.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.cta.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.cta.global.dec.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.global.and.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[28] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.global.and.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.global.or.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[32] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.global.or.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.global.xor.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[36] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.global.xor.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[39] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.cta.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.cta.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[43] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[45] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[46] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[47] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[48] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[51] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[53] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[54] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[56] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[61] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[63] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[64] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.cta.shared.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.cta.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[66] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.cta.shared.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[67] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[68] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[69] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[70] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[71] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[72] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[73] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[74] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[75] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[76] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[77] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[78] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[79] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[80] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[81] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.cta.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[82] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[83] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[84] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared::cta.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[85] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[86] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared::cta.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[87] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[88] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared::cta.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[89] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[90] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared::cta.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[91] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[92] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared::cta.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[93] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[94] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared::cta.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[95] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[96] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared::cta.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[97] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[98] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared::cta.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[99] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[100] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.cta.shared::cta.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[101] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[102] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared::cta.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[103] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[104] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.cta.shared::cta.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[105] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[106] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.cta.shared::cta.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[107] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[108] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.cta.shared::cta.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[109] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[110] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared::cta.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[111] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[112] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared::cta.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[113] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[114] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared::cta.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[115] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[116] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared::cta.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[117] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[118] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.cta.shared::cta.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[119] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[120] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.cta.shared::cta.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[121] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[122] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[123] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[124] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.cta.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[125] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_relaxed_gpu(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 65793ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[4] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.global.min.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.global.min.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.global.min.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[12] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.global.min.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.global.max.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.global.max.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.global.max.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.gpu.global.inc.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.gpu.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.gpu.global.dec.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.global.and.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[28] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.global.and.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[32] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.global.or.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.global.xor.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[36] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.global.xor.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[39] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.gpu.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[43] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[45] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[46] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[47] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[48] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[51] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[53] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[54] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[56] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[61] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[63] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.gpu.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[64] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.gpu.shared.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.gpu.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[66] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.gpu.shared.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[67] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[68] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[69] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[70] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[71] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[72] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[73] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[74] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[75] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[76] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[77] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[78] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[79] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[80] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[81] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.gpu.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[82] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[83] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[84] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared::cta.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[85] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[86] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared::cta.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[87] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[88] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared::cta.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[89] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[90] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared::cta.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[91] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[92] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared::cta.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[93] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[94] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared::cta.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[95] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[96] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared::cta.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[97] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[98] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared::cta.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[99] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[100] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.gpu.shared::cta.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[101] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[102] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared::cta.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[103] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[104] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.gpu.shared::cta.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[105] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[106] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.gpu.shared::cta.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[107] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[108] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.gpu.shared::cta.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[109] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[110] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared::cta.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[111] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[112] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared::cta.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[113] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[114] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared::cta.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[115] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[116] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared::cta.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[117] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[118] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.gpu.shared::cta.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[119] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[120] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.gpu.shared::cta.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[121] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[122] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[123] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[124] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.gpu.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[125] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_relaxed_sys(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 131586ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.global.add.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.global.add.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[4] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.global.add.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.global.min.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.global.min.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.global.min.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[12] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.global.min.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.global.max.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.global.max.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.global.max.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.global.max.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.sys.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.sys.global.inc.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.sys.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.sys.global.dec.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.global.and.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[28] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.global.and.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.global.or.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[32] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.global.or.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.global.xor.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[36] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.global.xor.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[39] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.sys.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.sys.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[43] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[45] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[46] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[47] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[48] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[51] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[53] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[54] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[56] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[61] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[63] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.sys.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[64] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.sys.shared.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.sys.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[66] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.sys.shared.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[67] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[68] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[69] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[70] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[71] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[72] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[73] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[74] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[75] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[76] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[77] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[78] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[79] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[80] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[81] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.sys.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[82] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[83] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[84] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared::cta.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[85] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[86] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared::cta.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[87] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[88] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared::cta.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[89] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[90] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared::cta.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[91] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[92] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared::cta.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[93] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[94] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared::cta.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[95] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[96] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared::cta.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[97] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[98] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared::cta.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[99] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[100] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.relaxed.sys.shared::cta.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[101] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[102] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared::cta.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[103] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[104] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.relaxed.sys.shared::cta.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[105] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[106] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.sys.shared::cta.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[107] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[108] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.relaxed.sys.shared::cta.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[109] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[110] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared::cta.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[111] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[112] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared::cta.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[113] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[114] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared::cta.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[115] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[116] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared::cta.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[117] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[118] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.relaxed.sys.shared::cta.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[119] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[120] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.relaxed.sys.shared::cta.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[121] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[122] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[123] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[124] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.relaxed.sys.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[125] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_acquire_cta(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 1118481ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[2] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[4] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[6] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[9] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.cta.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[11] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.cta.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[12] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[13] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[14] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[16] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[19] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.cta.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[21] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.cta.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[22] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[25] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.cta.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[36] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[43] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.cta.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.cta.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[45] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[46] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[47] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[48] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[51] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[53] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[54] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[56] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[61] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[63] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[64] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[66] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[67] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.cta.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[68] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_acquire_gpu(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 1184274ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[2] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[4] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[6] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[9] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[11] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.gpu.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[12] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[13] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[14] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[16] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[19] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[21] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.gpu.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[22] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[25] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.gpu.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.gpu.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[36] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[43] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.gpu.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[45] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[46] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[47] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[48] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[51] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[53] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[54] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[56] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[61] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[63] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[64] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[66] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[67] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.gpu.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[68] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_acquire_sys(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 1250067ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[2] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[4] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[6] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[9] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.sys.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[11] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.sys.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[12] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[13] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[14] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[16] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[19] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.sys.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[21] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.sys.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[22] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[25] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.sys.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.sys.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[36] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[43] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.sys.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.sys.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[45] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[46] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[47] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[48] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[51] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[53] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[54] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[56] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[61] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[63] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[64] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[66] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[67] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acquire.sys.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[68] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_release_cta(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 2236962ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.global.add.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.global.add.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[4] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.global.add.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.global.min.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.global.min.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.global.min.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[12] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.global.min.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.global.max.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.global.max.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.global.max.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.global.max.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.cta.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.cta.global.inc.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.cta.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.cta.global.dec.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.global.and.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[28] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.global.and.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.global.or.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[32] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.global.or.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.global.xor.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[36] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.global.xor.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[39] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.cta.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.cta.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[43] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[45] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[46] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[47] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[48] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[51] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[53] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[54] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[56] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[61] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[63] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[64] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.cta.shared.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.cta.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[66] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.cta.shared.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[67] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[68] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[69] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[70] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[71] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[72] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[73] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[74] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[75] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[76] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[77] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[78] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[79] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[80] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[81] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.cta.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[82] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.cta.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[83] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[84] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared::cta.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[85] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[86] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared::cta.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[87] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[88] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared::cta.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[89] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[90] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared::cta.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[91] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[92] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared::cta.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[93] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[94] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared::cta.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[95] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[96] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared::cta.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[97] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[98] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared::cta.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[99] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.cta.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[100] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.cta.shared::cta.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[101] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[102] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared::cta.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[103] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.cta.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[104] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.cta.shared::cta.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[105] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.cta.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[106] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.cta.shared::cta.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[107] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.cta.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[108] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.cta.shared::cta.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[109] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[110] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared::cta.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[111] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[112] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared::cta.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[113] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[114] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared::cta.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[115] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[116] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared::cta.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[117] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[118] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.cta.shared::cta.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[119] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[120] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.cta.shared::cta.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[121] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.cta.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[122] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.cta.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[123] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.cta.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[124] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.cta.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[125] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_release_gpu(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 2302755ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[4] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.global.min.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.global.min.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.global.min.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[12] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.global.min.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.global.max.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.global.max.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.global.max.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.global.max.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.gpu.global.inc.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.gpu.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.gpu.global.dec.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.global.and.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[28] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.global.and.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.global.or.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[32] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.global.or.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.global.xor.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[36] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.global.xor.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[39] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.gpu.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[43] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[45] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[46] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[47] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[48] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[51] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[53] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[54] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[56] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[61] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[63] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.gpu.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[64] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.gpu.shared.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.gpu.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[66] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.gpu.shared.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[67] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[68] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[69] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[70] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[71] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[72] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[73] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[74] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[75] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[76] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[77] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[78] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[79] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[80] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[81] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.gpu.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[82] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.gpu.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[83] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[84] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared::cta.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[85] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[86] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared::cta.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[87] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[88] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared::cta.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[89] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[90] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared::cta.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[91] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[92] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared::cta.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[93] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[94] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared::cta.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[95] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[96] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared::cta.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[97] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[98] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared::cta.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[99] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.gpu.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[100] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.gpu.shared::cta.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[101] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[102] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared::cta.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[103] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.gpu.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[104] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.gpu.shared::cta.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[105] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.gpu.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[106] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.gpu.shared::cta.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[107] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.gpu.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[108] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.gpu.shared::cta.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[109] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[110] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared::cta.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[111] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[112] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared::cta.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[113] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[114] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared::cta.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[115] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[116] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared::cta.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[117] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[118] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.gpu.shared::cta.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[119] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[120] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.gpu.shared::cta.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[121] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.gpu.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[122] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.gpu.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[123] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.gpu.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[124] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.gpu.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[125] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_release_sys(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 2368548ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.global.add.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[4] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.global.add.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.global.min.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.global.min.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.global.min.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[12] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.global.min.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.global.max.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.global.max.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.global.max.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.global.max.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.sys.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.sys.global.inc.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.sys.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.sys.global.dec.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.global.and.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[28] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.global.and.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.global.or.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[32] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.global.or.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.global.xor.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[36] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.global.xor.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[39] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.sys.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.sys.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[43] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[45] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[46] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[47] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[48] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[51] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[53] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[54] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[56] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[61] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[63] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.sys.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[64] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.sys.shared.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.sys.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[66] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.sys.shared.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[67] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[68] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[69] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[70] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[71] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[72] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[73] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[74] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[75] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[76] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[77] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[78] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[79] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[80] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[81] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.sys.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[82] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.sys.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[83] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[84] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared::cta.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[85] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[86] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared::cta.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[87] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[88] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared::cta.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[89] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[90] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared::cta.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[91] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[92] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared::cta.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[93] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[94] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared::cta.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[95] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[96] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared::cta.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[97] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[98] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared::cta.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[99] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.release.sys.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[100] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.release.sys.shared::cta.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[101] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[102] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared::cta.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[103] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.release.sys.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[104] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.release.sys.shared::cta.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[105] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.sys.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[106] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.sys.shared::cta.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[107] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.release.sys.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[108] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.release.sys.shared::cta.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[109] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[110] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared::cta.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[111] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[112] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared::cta.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[113] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[114] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared::cta.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[115] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[116] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared::cta.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[117] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[118] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.release.sys.shared::cta.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[119] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[120] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.release.sys.shared::cta.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[121] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.release.sys.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[122] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.release.sys.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[123] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.release.sys.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[124] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.release.sys.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[125] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_acq_rel_cta(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 3355443ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[2] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[4] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[6] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[9] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.cta.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[11] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.cta.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[12] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[13] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[14] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[16] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[19] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.cta.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[21] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.cta.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[22] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[25] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.cta.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[36] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[43] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.cta.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[45] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[46] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[47] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[48] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[51] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[53] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[54] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[56] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[61] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[63] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[64] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[66] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[67] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[68] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_acq_rel_gpu(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 3421236ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[2] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[4] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[6] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[9] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[11] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.gpu.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[12] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[13] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[14] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[16] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[19] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[21] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[22] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[25] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[36] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[43] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[45] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[46] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[47] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[48] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[51] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[53] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[54] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[56] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[61] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[63] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[64] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[66] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[67] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.gpu.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[68] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_acq_rel_sys(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 3487029ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[2] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[4] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[6] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[9] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.sys.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[11] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.sys.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[12] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[13] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[14] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[16] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[19] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.sys.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[21] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.sys.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[22] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[25] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.sys.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.sys.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[36] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[42] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[43] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.sys.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[44] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[45] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[46] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[47] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[48] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[49] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[50] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[51] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[52] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[53] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[54] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[55] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[56] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[57] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[58] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[59] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[60] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[61] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[62] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[63] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[64] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[65] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[66] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[67] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.acq_rel.sys.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[68] = {old, *sh_cell}; }
}

EMU_DEV void eval_lane(uint64_t* gl_scratch, uint64_t* gl_contend, uint64_t* sh_buf, Rec128* out) {
  const int tid = int(threadIdx.x);
  if (tid < RECORD_LANES) {
    uint64_t* gl_cell = &gl_scratch[tid];
    uint64_t* sh_cell = &sh_buf[tid];
    const uint64_t gl_addr = reinterpret_cast<uintptr_t>(gl_cell);
    const uint32_t sh_addr = uint32_t(__cvta_generic_to_shared(sh_cell));
    Rec128* my_rec = out + tid * FORMS;

    eval_relaxed_cta(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 0);
    eval_relaxed_gpu(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 126);
    eval_relaxed_sys(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 252);
    eval_acquire_cta(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 378);
    eval_acquire_gpu(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 447);
    eval_acquire_sys(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 516);
    eval_release_cta(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 585);
    eval_release_gpu(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 711);
    eval_release_sys(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 837);
    eval_acq_rel_cta(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 963);
    eval_acq_rel_gpu(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 1032);
    eval_acq_rel_sys(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 1101);
  }
  __syncthreads();

  // 12 dedicated cross-lane ordering & 32-lane contended slots
  uint64_t* sh_c = &sh_buf[THREADS];
  if (tid == 0) {
    for (int i = 0; i < 6; ++i) gl_contend[i] = 0ULL;
    for (int i = 0; i < 12; ++i) sh_c[i] = 0ULL;
    gl_contend[1] = 1000ULL;
    sh_c[9] = 0x7fffffffULL;
    sh_c[10] = 0x80000000ULL;
  }
  __syncthreads();

  const uint32_t h0 = uint32_t(__cvta_generic_to_shared(&sh_c[0]));
  const uint32_t h1 = uint32_t(__cvta_generic_to_shared(&sh_c[1]));
  const uint32_t h2 = uint32_t(__cvta_generic_to_shared(&sh_c[2]));
  const uint32_t h3 = uint32_t(__cvta_generic_to_shared(&sh_c[3]));
  const uint32_t h4 = uint32_t(__cvta_generic_to_shared(&sh_c[4]));
  const uint32_t h5 = uint32_t(__cvta_generic_to_shared(&sh_c[5]));

  // Producer lane 0 releases, consumer lane 1 acquires across __syncthreads()
  if (tid == 0) {
    uint64_t prev64 = 0, v0 = 0x1122334455667788ULL, v1 = 0x99aabbccddeeff01ULL;
    uint32_t prev32 = 0, v2 = 0x13579bdfu, z32 = 0u, v5 = 0xdeadbeefu;
    uint64_t v3 = 0xfeedfacecafebeefULL, v4 = 0x0102030405060708ULL, z64 = 0ULL;
    asm volatile("atom.release.cta.shared.exch.b64 %0, [%1], %2;" : "=l"(prev64) : "r"(h0), "l"(v0) : "memory");
    asm volatile("red.release.cta.shared::cta.add.u64 [%0], %1;" :: "r"(h1), "l"(v1) : "memory");
    asm volatile("atom.acq_rel.cta.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(prev32) : "r"(h2), "r"(z32), "r"(v2) : "memory");
    asm volatile("atom.release.gpu.shared.exch.b64 %0, [%1], %2;" : "=l"(prev64) : "r"(h3), "l"(v3) : "memory");
    asm volatile("atom.acq_rel.sys.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(prev64) : "r"(h4), "l"(z64), "l"(v4) : "memory");
    asm volatile("red.release.sys.shared.xor.b32 [%0], %1;" :: "r"(h5), "r"(v5) : "memory");
    (void)prev64; (void)prev32;
  }
  __syncthreads();
  Rec128* crec = out + RECORD_LANES * FORMS;
  if (tid == 1) {
    uint64_t a0 = 0, a1 = 0, a3 = 0, a4 = 0, z64 = 0ULL;
    uint32_t a2 = 0, a5 = 0, z32 = 0u;
    asm volatile("atom.acquire.cta.shared.add.u64 %0, [%1], %2;" : "=l"(a0) : "r"(h0), "l"(z64) : "memory");
    asm volatile("atom.acquire.cta.shared::cta.or.b64 %0, [%1], %2;" : "=l"(a1) : "r"(h1), "l"(z64) : "memory");
    asm volatile("atom.acquire.cta.shared.or.b32 %0, [%1], %2;" : "=r"(a2) : "r"(h2), "r"(z32) : "memory");
    asm volatile("atom.acquire.gpu.shared.add.u64 %0, [%1], %2;" : "=l"(a3) : "r"(h3), "l"(z64) : "memory");
    asm volatile("atom.acquire.sys.shared::cta.or.b64 %0, [%1], %2;" : "=l"(a4) : "r"(h4), "l"(z64) : "memory");
    asm volatile("atom.acquire.sys.shared.or.b32 %0, [%1], %2;" : "=r"(a5) : "r"(h5), "r"(z32) : "memory");
    crec[0] = {a0, sh_c[0]};
    crec[1] = {a1, sh_c[1]};
    crec[2] = {uint64_t(a2), uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[2]))};
    crec[3] = {a3, sh_c[3]};
    crec[4] = {a4, sh_c[4]};
    crec[5] = {uint64_t(a5), uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[5]))};
  }
  __syncthreads();

  // 32-lane contended ordered reductions & CAS-loop
  const uint64_t g0 = reinterpret_cast<uintptr_t>(&gl_contend[0]);
  const uint64_t g1 = reinterpret_cast<uintptr_t>(&gl_contend[1]);
  const uint64_t g2 = reinterpret_cast<uintptr_t>(&gl_contend[2]);
  const uint32_t s9 = uint32_t(__cvta_generic_to_shared(&sh_c[9]));
  const uint32_t s10 = uint32_t(__cvta_generic_to_shared(&sh_c[10]));
  const uint32_t s11 = uint32_t(__cvta_generic_to_shared(&sh_c[11]));

  uint32_t r32 = 0, v32 = uint32_t(tid + 1), sv = uint32_t(tid - 16);
  uint64_t r64 = 0, v64 = uint64_t(tid + 1) * 100ULL, bit = 1ULL << (tid * 2);
  asm volatile("atom.acq_rel.cta.global.add.u32 %0, [%1], %2;" : "=r"(r32) : "l"(g0), "r"(v32) : "memory");
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(g1), "l"(v64) : "memory");
  asm volatile("atom.relaxed.sys.global.or.b64 %0, [%1], %2;" : "=l"(r64) : "l"(g2), "l"(bit) : "memory");
  asm volatile("atom.acq_rel.cta.shared.min.s32 %0, [%1], %2;" : "=r"(r32) : "r"(s9), "r"(sv) : "memory");
  asm volatile("atom.acq_rel.cta.shared.max.s32 %0, [%1], %2;" : "=r"(r32) : "r"(s10), "r"(sv) : "memory");
  uint32_t expected = 0;
  for (;;) {
    uint32_t desired = expected + uint32_t(tid + 1);
    uint32_t prev = 0;
    asm volatile("atom.acq_rel.cta.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(prev) : "r"(s11), "r"(expected), "r"(desired) : "memory");
    if (prev == expected) break;
    expected = prev;
  }
  (void)r32; (void)r64;
  __syncthreads();

  if (tid == 0) {
    crec[6] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&gl_contend[0]))};
    crec[7] = {0ULL, gl_contend[1]};
    crec[8] = {0ULL, gl_contend[2]};
    crec[9] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[9]))};
    crec[10] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[10]))};
    crec[11] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[11]))};
  }
}

#ifdef __CUDACC__
__global__ void eval_kernel(uint64_t* gl_scratch, uint64_t* gl_contend, Rec128* out) {
  __shared__ alignas(16) uint64_t sh_buf[THREADS + 16];
  eval_lane(gl_scratch, gl_contend, sh_buf, out);
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;

#ifndef __CUDACC__
  alignas(16) static uint8_t sh_region[(THREADS + 16) * sizeof(uint64_t) + 4096];
  emu::B.sm = sh_region;
  emu::B.sm_cap = sizeof(sh_region);
  emu::device_shared_addresses(true);
  if (std::strcmp(argv[1], "--null-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), (THREADS + 16) * sizeof(uint64_t), [&]() {
      if (threadIdx.x == 0) {
        uint64_t p = 0; uint32_t old = 0, v = 1;
        asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned-u64") == 0) {
    static uint64_t buf[2] = {0, 0};
    emu::run_grid(dim3(1), dim3(32), (THREADS + 16) * sizeof(uint64_t), [&]() {
      if (threadIdx.x == 0) {
        uint64_t p = reinterpret_cast<uintptr_t>(buf) + 4; uint64_t old = 0, v = 1;
        asm volatile("atom.acquire.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
      }
    });
    return 0;
  }
#endif

  std::vector<Rec128> h_out(TOTAL_RECS, Rec128{0, 0});

#ifdef __CUDACC__
  uint64_t *d_scratch = nullptr, *d_contend = nullptr;
  Rec128* d_out = nullptr;
  const size_t out_bytes = h_out.size() * sizeof(Rec128);
  if (cudaMalloc(&d_scratch, THREADS * sizeof(uint64_t)) != cudaSuccess ||
      cudaMalloc(&d_contend, 8 * sizeof(uint64_t)) != cudaSuccess ||
      cudaMalloc(&d_out, out_bytes) != cudaSuccess) return 3;
  eval_kernel<<<1, THREADS>>>(d_scratch, d_contend, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost);
  cudaFree(d_scratch); cudaFree(d_contend); cudaFree(d_out);
#else
  std::vector<uint64_t> h_scratch(THREADS, 0), h_contend(8, 0);
  emu::run_grid(dim3(1), dim3(THREADS), (THREADS + 16) * sizeof(uint64_t), [&]() {
    eval_lane(h_scratch.data(), h_contend.data(), reinterpret_cast<uint64_t*>(emu::B.sm), h_out.data());
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(Rec128);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
