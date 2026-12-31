// SPDX-License-Identifier: Apache-2.0
// Day-1 per-form non-aliased GB10 vs CPU emulator replay for all 126 sm_121a
// PTX ISA 9.5 Section 9.7.12 plain integer scalar atom & red forms + 9 contended multi-lane checks.
// Output: 32 threads x 126 Rec128 (64,512 B) + 9 contended Rec128 (144 B) = 64,656 B, zero hash folding.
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
static constexpr int FORMS = 126;
static constexpr int CONTENDED = 9;
static constexpr int TOTAL_RECS = THREADS * FORMS + CONTENDED;  // 4,041 recs = 64,656 bytes

EMU_HD uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

EMU_NOINLINE void eval_space_global(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  (void)gl_addr; (void)gl_cell; (void)sh_addr; (void)sh_cell;
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 0ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.global.add.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.global.add.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[4] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.global.add.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.global.min.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.global.min.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.global.min.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[10] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.global.min.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.global.min.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[12] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.global.min.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.global.max.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.global.max.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.global.max.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.global.max.s32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[18] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.global.max.u64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.global.max.s64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[20] = {old, *gl_cell}; }
  { *gl_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.global.max.s64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.global.inc.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.global.dec.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.global.dec.u32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.global.and.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[28] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.global.and.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.global.or.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[32] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.global.or.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.global.xor.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.global.xor.b32 [%0], %1;" :: "l"(gl_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.global.xor.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[36] = {old, *gl_cell}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.global.xor.b64 [%0], %1;" :: "l"(gl_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(gl_addr), "l"(val) : "memory");
    rec[39] = {old, *gl_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(gl_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(gl_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *gl_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *gl_cell}; }
}

EMU_NOINLINE void eval_space_shared(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  (void)gl_addr; (void)gl_cell; (void)sh_addr; (void)sh_cell;
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 65793ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[4] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[10] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[12] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[18] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[20] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.shared.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.shared.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.shared.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.shared.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[36] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.shared.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
}

EMU_NOINLINE void eval_space_shared_cta(uint64_t gl_addr, uint64_t* gl_cell, uint32_t sh_addr, uint64_t* sh_cell, int tid, Rec128* rec) {
  (void)gl_addr; (void)gl_cell; (void)sh_addr; (void)sh_cell;
  const uint64_t s = mix64(uint64_t(tid + 1) ^ 131586ULL);
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[0] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared::cta.add.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[1] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared::cta.add.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[2] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared::cta.add.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[3] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared::cta.add.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[4] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared::cta.add.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[5] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared::cta.min.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[6] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared::cta.min.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[7] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared::cta.min.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[8] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared::cta.min.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[9] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared::cta.min.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[10] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared::cta.min.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[11] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared::cta.min.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[12] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared::cta.min.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[13] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared::cta.max.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[14] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared::cta.max.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[15] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u), old = 0;
    asm volatile("atom.shared::cta.max.s32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[16] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid & 1) ? 0x80000005u : 0x00000007u);
    uint32_t val = ((tid & 2) ? 0xfffffff0u : 0x00000003u);
    asm volatile("red.shared::cta.max.s32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[17] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared::cta.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[18] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared::cta.max.u64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[19] = {0ULL, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL), old = 0;
    asm volatile("atom.shared::cta.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[20] = {old, *sh_cell}; }
  { *sh_cell = ((tid & 1) ? 0x8000000000000005ULL : 0x0000000000000007ULL);
    uint64_t val = ((tid & 2) ? 0xfffffffffffffff0ULL : 0x0000000000000003ULL);
    asm volatile("red.shared::cta.max.s64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[21] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[22] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 7u : 9u));
    uint32_t val = (7u);
    asm volatile("red.shared::cta.inc.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[23] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u), old = 0;
    asm volatile("atom.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[24] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = ((tid % 3 == 0) ? 4u : ((tid % 3 == 1) ? 0u : 9u));
    uint32_t val = (7u);
    asm volatile("red.shared::cta.dec.u32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[25] = {0ULL, uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared::cta.and.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[26] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared::cta.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[27] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared::cta.and.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[28] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared::cta.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[29] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared::cta.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[30] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared::cta.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[31] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared::cta.or.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[32] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared::cta.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[33] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared::cta.xor.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[34] = {uint64_t(old), uint64_t(*p32)}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL)));
    asm volatile("red.shared::cta.xor.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");
    rec[35] = {0ULL, uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared::cta.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[36] = {old, *sh_cell}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL));
    asm volatile("red.shared::cta.xor.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");
    rec[37] = {0ULL, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t val = (uint32_t(mix64(s ^ 0x33ULL))), old = 0;
    asm volatile("atom.shared::cta.exch.b32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");
    rec[38] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t val = (mix64(s ^ 0x77ULL)), old = 0;
    asm volatile("atom.shared::cta.exch.b64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");
    rec[39] = {old, *sh_cell}; }
  { uint32_t* p32 = reinterpret_cast<uint32_t*>(sh_cell); *p32 = (uint32_t(s));
    uint32_t cmp = ((tid & 1) ? uint32_t(s) : (uint32_t(s) ^ 1u)), val = (uint32_t(s ^ 0x55aa1234u)), old = 0;
    asm volatile("atom.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(sh_addr), "r"(cmp), "r"(val) : "memory");
    rec[40] = {uint64_t(old), uint64_t(*p32)}; }
  { *sh_cell = (s);
    uint64_t cmp = ((tid & 1) ? s : (s ^ 1ULL)), val = (s ^ 0x55aa55aa12345678ULL), old = 0;
    asm volatile("atom.shared::cta.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(sh_addr), "l"(cmp), "l"(val) : "memory");
    rec[41] = {old, *sh_cell}; }
}

EMU_DEV void eval_lane(uint64_t* gl_scratch, uint64_t* gl_contend, uint64_t* sh_buf, Rec128* out) {
  const int tid = int(threadIdx.x);
  uint64_t* gl_cell = &gl_scratch[tid];
  uint64_t* sh_cell = &sh_buf[tid];
  const uint64_t gl_addr = reinterpret_cast<uintptr_t>(gl_cell);
  const uint32_t sh_addr = uint32_t(__cvta_generic_to_shared(sh_cell));
  Rec128* my_rec = out + tid * FORMS;

  eval_space_global(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 0);
  eval_space_shared(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 42);
  eval_space_shared_cta(gl_addr, gl_cell, sh_addr, sh_cell, tid, my_rec + 84);

  // 9 multi-lane contended operations (all 32 threads hammer shared/global cells simultaneously)
  uint64_t* sh_c = &sh_buf[THREADS];
  if (tid == 0) {
    gl_contend[0] = 0;                 // atom.global.add.u32
    gl_contend[1] = 1000ULL;           // red.global.add.u64
    gl_contend[2] = 0ULL;              // atom.global.or.b64
    sh_c[0] = 0;                       // atom.shared.add.u32
    sh_c[1] = 0;                       // red.shared::cta.add.s32
    sh_c[2] = 0x7fffffffULL;           // atom.shared.min.s32
    sh_c[3] = 0x80000000ULL;           // atom.shared.max.s32
    sh_c[4] = 0;                       // atom.shared.xor.b32
    sh_c[5] = 0;                       // atom.shared::cta.cas.b32 CAS-loop sum
  }
  __syncthreads();

  const uint64_t g0 = reinterpret_cast<uintptr_t>(&gl_contend[0]);
  const uint64_t g1 = reinterpret_cast<uintptr_t>(&gl_contend[1]);
  const uint64_t g2 = reinterpret_cast<uintptr_t>(&gl_contend[2]);
  const uint32_t s0 = uint32_t(__cvta_generic_to_shared(&sh_c[0]));
  const uint32_t s1 = uint32_t(__cvta_generic_to_shared(&sh_c[1]));
  const uint32_t s2 = uint32_t(__cvta_generic_to_shared(&sh_c[2]));
  const uint32_t s3 = uint32_t(__cvta_generic_to_shared(&sh_c[3]));
  const uint32_t s4 = uint32_t(__cvta_generic_to_shared(&sh_c[4]));
  const uint32_t s5 = uint32_t(__cvta_generic_to_shared(&sh_c[5]));

  uint32_t r32 = 0, v32 = uint32_t(tid + 1);
  uint64_t r64 = 0, v64 = uint64_t(tid + 1) * 100ULL;
  asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(r32) : "l"(g0), "r"(v32) : "memory");
  asm volatile("red.global.add.u64 [%0], %1;" :: "l"(g1), "l"(v64) : "memory");
  uint64_t bit = 1ULL << (tid * 2);
  asm volatile("atom.global.or.b64 %0, [%1], %2;" : "=l"(r64) : "l"(g2), "l"(bit) : "memory");
  asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(r32) : "r"(s0), "r"(v32) : "memory");
  uint32_t sv = uint32_t(tid - 16);
  asm volatile("red.shared::cta.add.s32 [%0], %1;" :: "r"(s1), "r"(sv) : "memory");
  asm volatile("atom.shared.min.s32 %0, [%1], %2;" : "=r"(r32) : "r"(s2), "r"(sv) : "memory");
  asm volatile("atom.shared.max.s32 %0, [%1], %2;" : "=r"(r32) : "r"(s3), "r"(sv) : "memory");
  uint32_t xv = (1u << tid) ^ 0xa5a50000u;
  asm volatile("atom.shared.xor.b32 %0, [%1], %2;" : "=r"(r32) : "r"(s4), "r"(xv) : "memory");
  // Contended CAS-loop sum on shared::cta
  uint32_t expected = 0;
  for (;;) {
    uint32_t desired = expected + uint32_t(tid + 1);
    uint32_t prev = 0;
    asm volatile("atom.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(prev) : "r"(s5), "r"(expected), "r"(desired) : "memory");
    if (prev == expected) break;
    expected = prev;
  }
  __syncthreads();

  if (tid == 0) {
    Rec128* crec = out + THREADS * FORMS;
    crec[0] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&gl_contend[0]))};
    crec[1] = {0ULL, gl_contend[1]};
    crec[2] = {0ULL, gl_contend[2]};
    crec[3] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[0]))};
    crec[4] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[1]))};
    crec[5] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[2]))};
    crec[6] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[3]))};
    crec[7] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[4]))};
    crec[8] = {0ULL, uint64_t(*reinterpret_cast<uint32_t*>(&sh_c[5]))};
  }
}

#ifdef __CUDACC__
__global__ void eval_kernel(uint64_t* gl_scratch, uint64_t* gl_contend, Rec128* out) {
  __shared__ alignas(16) uint64_t sh_buf[THREADS + 8];
  eval_lane(gl_scratch, gl_contend, sh_buf, out);
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;

#ifndef __CUDACC__
  alignas(16) static uint8_t sh_region[(THREADS + 8) * sizeof(uint64_t) + 4096];
  emu::B.sm = sh_region;
  emu::B.sm_cap = sizeof(sh_region);
  emu::device_shared_addresses(true);
  if (std::strcmp(argv[1], "--null-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), (THREADS + 8) * sizeof(uint64_t), [&]() {
      if (threadIdx.x == 0) {
        uint64_t p = 0; uint32_t old = 0, v = 1;
        asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned-u64") == 0) {
    static uint64_t buf[2] = {0, 0};
    emu::run_grid(dim3(1), dim3(32), (THREADS + 8) * sizeof(uint64_t), [&]() {
      if (threadIdx.x == 0) {
        uint64_t p = reinterpret_cast<uintptr_t>(buf) + 4; uint64_t old = 0, v = 1;
        asm volatile("atom.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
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
  emu::run_grid(dim3(1), dim3(THREADS), (THREADS + 8) * sizeof(uint64_t), [&]() {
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
