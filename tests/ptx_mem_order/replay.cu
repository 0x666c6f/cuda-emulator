// SPDX-License-Identifier: Apache-2.0
// Per-form non-aliased GB10 vs CPU emulator replay for all 396 sm_121a PTX ISA 9.5 Section 9.7.8
// memory-ordered ld/st forms (198 dedicated per-form pair slots + 6 cross-lane release/acquire
// handoff slots = 204 uint64_t slots/thread x 32 threads = 52,224 bytes, zero hash folding).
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
#include "ptx_traps.h"
#define EMU_HD
#define EMU_DEV
#define EMU_NOINLINE __attribute__((noinline))
#endif

namespace {

constexpr int BLOCKS = 1;
constexpr int THREADS = 32;
constexpr int N = BLOCKS * THREADS;
constexpr int SLOTS_PER_THREAD = 204;  // 198 per-form pair slots + 6 cross-lane handoff slots

EMU_HD uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

EMU_NOINLINE void eval_scope_cta(uint64_t gl_addr, uint32_t sh_addr, uint64_t seed, uint64_t* rec) {
  { uint16_t v = uint16_t(seed + 0u), r = 0; asm volatile("st.relaxed.cta.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[0] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 1u), r = 0; asm volatile("st.relaxed.cta.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[1] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 2u), r = 0; asm volatile("st.relaxed.cta.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[2] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1520856340u), r = 0; asm volatile("st.relaxed.cta.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[3] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4175292101u), r = 0; asm volatile("st.relaxed.cta.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[4] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2534760566u), r = 0; asm volatile("st.relaxed.cta.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[5] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 6u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.cta.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.cta.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[6] = uint64_t(rb); }
  { uint64_t v = seed ^ 17418742259747381416ULL, r = 0; asm volatile("st.relaxed.cta.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[7] = r; }
  { uint64_t v = seed ^ 10372713005361028285ULL, r = 0; asm volatile("st.relaxed.cta.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[8] = r; }
  { uint64_t v = seed ^ 3326683750974675154ULL, r = 0; asm volatile("st.relaxed.cta.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[9] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 10ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.cta.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.cta.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[10] = rb; }
  { uint16_t v = uint16_t(seed + 11u), r = 0; asm volatile("st.release.cta.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[11] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 12u), r = 0; asm volatile("st.release.cta.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[12] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 13u), r = 0; asm volatile("st.release.cta.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[13] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 654878639u), r = 0; asm volatile("st.release.cta.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[14] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3309314400u), r = 0; asm volatile("st.release.cta.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[15] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1668782865u), r = 0; asm volatile("st.release.cta.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[16] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 17u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.cta.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.cta.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[17] = uint64_t(rb); }
  { uint64_t v = seed ^ 13699396756335703439ULL, r = 0; asm volatile("st.release.cta.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[18] = r; }
  { uint64_t v = seed ^ 6653367501949350308ULL, r = 0; asm volatile("st.release.cta.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[19] = r; }
  { uint64_t v = seed ^ 18054082321272548793ULL, r = 0; asm volatile("st.release.cta.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[20] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 21ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.cta.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.cta.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[21] = rb; }
  { uint16_t v = uint16_t(seed + 22u), r = 0; asm volatile("st.relaxed.cta.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[22] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 23u), r = 0; asm volatile("st.relaxed.cta.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[23] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 24u), r = 0; asm volatile("st.relaxed.cta.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[24] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4083868234u), r = 0; asm volatile("st.relaxed.cta.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[25] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2443336699u), r = 0; asm volatile("st.relaxed.cta.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[26] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 802805164u), r = 0; asm volatile("st.relaxed.cta.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[27] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 28u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.cta.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.cta.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[28] = uint64_t(rb); }
  { uint64_t v = seed ^ 9980051252924025462ULL, r = 0; asm volatile("st.relaxed.cta.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[29] = r; }
  { uint64_t v = seed ^ 2934021998537672331ULL, r = 0; asm volatile("st.relaxed.cta.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[30] = r; }
  { uint64_t v = seed ^ 14334736817860870816ULL, r = 0; asm volatile("st.relaxed.cta.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[31] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 32ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.cta.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.cta.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[32] = rb; }
  { uint16_t v = uint16_t(seed + 33u), r = 0; asm volatile("st.release.cta.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[33] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 34u), r = 0; asm volatile("st.release.cta.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[34] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 35u), r = 0; asm volatile("st.release.cta.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[35] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3217890533u), r = 0; asm volatile("st.release.cta.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[36] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1577358998u), r = 0; asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[37] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4231794759u), r = 0; asm volatile("st.release.cta.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[38] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 39u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.cta.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.cta.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[39] = uint64_t(rb); }
  { uint64_t v = seed ^ 6260705749512347485ULL, r = 0; asm volatile("st.release.cta.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[40] = r; }
  { uint64_t v = seed ^ 17661420568835545970ULL, r = 0; asm volatile("st.release.cta.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[41] = r; }
  { uint64_t v = seed ^ 10615391314449192839ULL, r = 0; asm volatile("st.release.cta.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[42] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 43ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.cta.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.cta.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[43] = rb; }
  { uint16_t v = uint16_t(seed + 44u), r = 0; asm volatile("st.relaxed.cta.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[44] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 45u), r = 0; asm volatile("st.relaxed.cta.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[45] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 46u), r = 0; asm volatile("st.relaxed.cta.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[46] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2351912832u), r = 0; asm volatile("st.relaxed.cta.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[47] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 711381297u), r = 0; asm volatile("st.relaxed.cta.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[48] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3365817058u), r = 0; asm volatile("st.relaxed.cta.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[49] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 50u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.cta.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[50] = uint64_t(rb); }
  { uint64_t v = seed ^ 2541360246100669508ULL, r = 0; asm volatile("st.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[51] = r; }
  { uint64_t v = seed ^ 13942075065423867993ULL, r = 0; asm volatile("st.relaxed.cta.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[52] = r; }
  { uint64_t v = seed ^ 6896045811037514862ULL, r = 0; asm volatile("st.relaxed.cta.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[53] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 54ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.cta.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[54] = rb; }
  { uint16_t v = uint16_t(seed + 55u), r = 0; asm volatile("st.release.cta.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[55] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 56u), r = 0; asm volatile("st.release.cta.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[56] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 57u), r = 0; asm volatile("st.release.cta.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[57] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1485935131u), r = 0; asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[58] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4140370892u), r = 0; asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[59] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2499839357u), r = 0; asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[60] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 61u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.cta.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.cta.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[61] = uint64_t(rb); }
  { uint64_t v = seed ^ 17268758816398543147ULL, r = 0; asm volatile("st.release.cta.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[62] = r; }
  { uint64_t v = seed ^ 10222729562012190016ULL, r = 0; asm volatile("st.release.cta.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[63] = r; }
  { uint64_t v = seed ^ 3176700307625836885ULL, r = 0; asm volatile("st.release.cta.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[64] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 65ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.cta.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.cta.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[65] = rb; }
}

EMU_NOINLINE void eval_scope_gpu(uint64_t gl_addr, uint32_t sh_addr, uint64_t seed, uint64_t* rec) {
  { uint16_t v = uint16_t(seed + 66u), r = 0; asm volatile("st.relaxed.gpu.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[0] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 67u), r = 0; asm volatile("st.relaxed.gpu.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[1] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 68u), r = 0; asm volatile("st.relaxed.gpu.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[2] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 619957430u), r = 0; asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[3] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3274393191u), r = 0; asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[4] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1633861656u), r = 0; asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[5] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 72u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[6] = uint64_t(rb); }
  { uint64_t v = seed ^ 13549413312986865170ULL, r = 0; asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[7] = r; }
  { uint64_t v = seed ^ 6503384058600512039ULL, r = 0; asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[8] = r; }
  { uint64_t v = seed ^ 17904098877923710524ULL, r = 0; asm volatile("st.relaxed.gpu.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[9] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 76ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.gpu.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.gpu.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[10] = rb; }
  { uint16_t v = uint16_t(seed + 77u), r = 0; asm volatile("st.release.gpu.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[11] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 78u), r = 0; asm volatile("st.release.gpu.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[12] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 79u), r = 0; asm volatile("st.release.gpu.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[13] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4048947025u), r = 0; asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[14] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2408415490u), r = 0; asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[15] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 767883955u), r = 0; asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[16] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 83u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.gpu.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[17] = uint64_t(rb); }
  { uint64_t v = seed ^ 9830067809575187193ULL, r = 0; asm volatile("st.release.gpu.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[18] = r; }
  { uint64_t v = seed ^ 2784038555188834062ULL, r = 0; asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[19] = r; }
  { uint64_t v = seed ^ 14184753374512032547ULL, r = 0; asm volatile("st.release.gpu.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[20] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 87ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.gpu.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.gpu.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[21] = rb; }
  { uint16_t v = uint16_t(seed + 88u), r = 0; asm volatile("st.relaxed.gpu.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[22] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 89u), r = 0; asm volatile("st.relaxed.gpu.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[23] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 90u), r = 0; asm volatile("st.relaxed.gpu.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[24] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3182969324u), r = 0; asm volatile("st.relaxed.gpu.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[25] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1542437789u), r = 0; asm volatile("st.relaxed.gpu.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[26] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4196873550u), r = 0; asm volatile("st.relaxed.gpu.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[27] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 94u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.gpu.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.gpu.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[28] = uint64_t(rb); }
  { uint64_t v = seed ^ 6110722306163509216ULL, r = 0; asm volatile("st.relaxed.gpu.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[29] = r; }
  { uint64_t v = seed ^ 17511437125486707701ULL, r = 0; asm volatile("st.relaxed.gpu.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[30] = r; }
  { uint64_t v = seed ^ 10465407871100354570ULL, r = 0; asm volatile("st.relaxed.gpu.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[31] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 98ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.gpu.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.gpu.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[32] = rb; }
  { uint16_t v = uint16_t(seed + 99u), r = 0; asm volatile("st.release.gpu.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[33] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 100u), r = 0; asm volatile("st.release.gpu.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[34] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 101u), r = 0; asm volatile("st.release.gpu.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[35] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2316991623u), r = 0; asm volatile("st.release.gpu.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[36] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 676460088u), r = 0; asm volatile("st.release.gpu.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[37] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3330895849u), r = 0; asm volatile("st.release.gpu.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[38] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 105u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.gpu.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.gpu.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[39] = uint64_t(rb); }
  { uint64_t v = seed ^ 2391376802751831239ULL, r = 0; asm volatile("st.release.gpu.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[40] = r; }
  { uint64_t v = seed ^ 13792091622075029724ULL, r = 0; asm volatile("st.release.gpu.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[41] = r; }
  { uint64_t v = seed ^ 6746062367688676593ULL, r = 0; asm volatile("st.release.gpu.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[42] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 109ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.gpu.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.gpu.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[43] = rb; }
  { uint16_t v = uint16_t(seed + 110u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[44] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 111u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[45] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 112u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[46] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1451013922u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[47] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4105449683u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[48] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2464918148u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[49] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 116u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.gpu.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[50] = uint64_t(rb); }
  { uint64_t v = seed ^ 17118775373049704878ULL, r = 0; asm volatile("st.relaxed.gpu.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[51] = r; }
  { uint64_t v = seed ^ 10072746118663351747ULL, r = 0; asm volatile("st.relaxed.gpu.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[52] = r; }
  { uint64_t v = seed ^ 3026716864276998616ULL, r = 0; asm volatile("st.relaxed.gpu.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[53] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 120ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.gpu.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[54] = rb; }
  { uint16_t v = uint16_t(seed + 121u), r = 0; asm volatile("st.release.gpu.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[55] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 122u), r = 0; asm volatile("st.release.gpu.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[56] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 123u), r = 0; asm volatile("st.release.gpu.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[57] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 585036221u), r = 0; asm volatile("st.release.gpu.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[58] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3239471982u), r = 0; asm volatile("st.release.gpu.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[59] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1598940447u), r = 0; asm volatile("st.release.gpu.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[60] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 127u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.gpu.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[61] = uint64_t(rb); }
  { uint64_t v = seed ^ 13399429869638026901ULL, r = 0; asm volatile("st.release.gpu.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[62] = r; }
  { uint64_t v = seed ^ 6353400615251673770ULL, r = 0; asm volatile("st.release.gpu.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[63] = r; }
  { uint64_t v = seed ^ 17754115434574872255ULL, r = 0; asm volatile("st.release.gpu.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[64] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 131ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.gpu.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[65] = rb; }
}

EMU_NOINLINE void eval_scope_sys(uint64_t gl_addr, uint32_t sh_addr, uint64_t seed, uint64_t* rec) {
  { uint16_t v = uint16_t(seed + 132u), r = 0; asm volatile("st.relaxed.sys.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[0] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 133u), r = 0; asm volatile("st.relaxed.sys.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[1] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 134u), r = 0; asm volatile("st.relaxed.sys.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[2] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4014025816u), r = 0; asm volatile("st.relaxed.sys.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[3] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2373494281u), r = 0; asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[4] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 732962746u), r = 0; asm volatile("st.relaxed.sys.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[5] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 138u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[6] = uint64_t(rb); }
  { uint64_t v = seed ^ 9680084366226348924ULL, r = 0; asm volatile("st.relaxed.sys.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[7] = r; }
  { uint64_t v = seed ^ 2634055111839995793ULL, r = 0; asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[8] = r; }
  { uint64_t v = seed ^ 14034769931163194278ULL, r = 0; asm volatile("st.relaxed.sys.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[9] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 142ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.sys.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.sys.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[10] = rb; }
  { uint16_t v = uint16_t(seed + 143u), r = 0; asm volatile("st.release.sys.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[11] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 144u), r = 0; asm volatile("st.release.sys.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[12] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 145u), r = 0; asm volatile("st.release.sys.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); rec[13] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3148048115u), r = 0; asm volatile("st.release.sys.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[14] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1507516580u), r = 0; asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[15] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4161952341u), r = 0; asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); rec[16] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 149u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.sys.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.sys.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[17] = uint64_t(rb); }
  { uint64_t v = seed ^ 5960738862814670947ULL, r = 0; asm volatile("st.release.sys.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[18] = r; }
  { uint64_t v = seed ^ 17361453682137869432ULL, r = 0; asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[19] = r; }
  { uint64_t v = seed ^ 10315424427751516301ULL, r = 0; asm volatile("st.release.sys.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); rec[20] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 153ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.sys.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.sys.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[21] = rb; }
  { uint16_t v = uint16_t(seed + 154u), r = 0; asm volatile("st.relaxed.sys.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[22] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 155u), r = 0; asm volatile("st.relaxed.sys.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[23] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 156u), r = 0; asm volatile("st.relaxed.sys.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[24] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2282070414u), r = 0; asm volatile("st.relaxed.sys.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[25] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 641538879u), r = 0; asm volatile("st.relaxed.sys.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[26] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3295974640u), r = 0; asm volatile("st.relaxed.sys.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[27] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 160u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.sys.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.sys.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[28] = uint64_t(rb); }
  { uint64_t v = seed ^ 2241393359402992970ULL, r = 0; asm volatile("st.relaxed.sys.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[29] = r; }
  { uint64_t v = seed ^ 13642108178726191455ULL, r = 0; asm volatile("st.relaxed.sys.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[30] = r; }
  { uint64_t v = seed ^ 6596078924339838324ULL, r = 0; asm volatile("st.relaxed.sys.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[31] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 164ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.sys.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.sys.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[32] = rb; }
  { uint16_t v = uint16_t(seed + 165u), r = 0; asm volatile("st.release.sys.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[33] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 166u), r = 0; asm volatile("st.release.sys.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[34] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 167u), r = 0; asm volatile("st.release.sys.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[35] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1416092713u), r = 0; asm volatile("st.release.sys.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[36] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 4070528474u), r = 0; asm volatile("st.release.sys.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[37] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2429996939u), r = 0; asm volatile("st.release.sys.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[38] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 171u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.sys.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.sys.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[39] = uint64_t(rb); }
  { uint64_t v = seed ^ 16968791929700866609ULL, r = 0; asm volatile("st.release.sys.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[40] = r; }
  { uint64_t v = seed ^ 9922762675314513478ULL, r = 0; asm volatile("st.release.sys.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[41] = r; }
  { uint64_t v = seed ^ 2876733420928160347ULL, r = 0; asm volatile("st.release.sys.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[42] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 175ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.sys.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.sys.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[43] = rb; }
  { uint16_t v = uint16_t(seed + 176u), r = 0; asm volatile("st.relaxed.sys.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[44] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 177u), r = 0; asm volatile("st.relaxed.sys.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[45] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 178u), r = 0; asm volatile("st.relaxed.sys.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[46] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 550115012u), r = 0; asm volatile("st.relaxed.sys.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[47] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3204550773u), r = 0; asm volatile("st.relaxed.sys.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[48] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 1564019238u), r = 0; asm volatile("st.relaxed.sys.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[49] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 182u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.sys.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[50] = uint64_t(rb); }
  { uint64_t v = seed ^ 13249446426289188632ULL, r = 0; asm volatile("st.relaxed.sys.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[51] = r; }
  { uint64_t v = seed ^ 6203417171902835501ULL, r = 0; asm volatile("st.relaxed.sys.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[52] = r; }
  { uint64_t v = seed ^ 17604131991226033986ULL, r = 0; asm volatile("st.relaxed.sys.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[53] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 186ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.sys.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[54] = rb; }
  { uint16_t v = uint16_t(seed + 187u), r = 0; asm volatile("st.release.sys.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[55] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 188u), r = 0; asm volatile("st.release.sys.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[56] = uint64_t(r); }
  { uint16_t v = uint16_t(seed + 189u), r = 0; asm volatile("st.release.sys.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); rec[57] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 3979104607u), r = 0; asm volatile("st.release.sys.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[58] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 2338573072u), r = 0; asm volatile("st.release.sys.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[59] = uint64_t(r); }
  { uint32_t v = uint32_t(seed ^ 698041537u), r = 0; asm volatile("st.release.sys.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); rec[60] = uint64_t(r); }
  { uint32_t vb = uint32_t(0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 193u)), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.sys.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.sys.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); rec[61] = uint64_t(rb); }
  { uint64_t v = seed ^ 9530100922877510655ULL, r = 0; asm volatile("st.release.sys.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[62] = r; }
  { uint64_t v = seed ^ 2484071668491157524ULL, r = 0; asm volatile("st.release.sys.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[63] = r; }
  { uint64_t v = seed ^ 13884786487814356009ULL, r = 0; asm volatile("st.release.sys.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); rec[64] = r; }
  { uint64_t vb = 0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 197ULL), rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.sys.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.sys.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); rec[65] = rb; }
}

EMU_DEV void eval_lane(uint64_t* global_scratch, uint64_t* sh_buf, uint64_t* out) {
  const int tid = int(threadIdx.x);
  const int gid = int(blockIdx.x * blockDim.x + threadIdx.x);
  const uint64_t seed = splitmix64(uint64_t(gid + 1));
  const uint64_t gl_addr = reinterpret_cast<uintptr_t>(&global_scratch[gid]);
  const uint32_t sh_addr = uint32_t(__cvta_generic_to_shared(&sh_buf[tid]));
  const uint32_t peer_sh = uint32_t(__cvta_generic_to_shared(&sh_buf[tid ^ 1]));
  uint64_t* rec = out + gid * SLOTS_PER_THREAD;

  eval_scope_cta(gl_addr, sh_addr, seed, rec + 0);
  eval_scope_gpu(gl_addr, sh_addr, seed ^ 0x1111ULL, rec + 66);
  eval_scope_sys(gl_addr, sh_addr, seed ^ 0x2222ULL, rec + 132);

  // 6 dedicated cross-lane release/acquire handoff slots (198..203) across __syncthreads():
  uint64_t r = 0;
  const uint64_t payload0 = seed ^ 0xcafebabe00000001ULL;
  asm volatile("st.release.cta.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(payload0) : "memory");
  __syncthreads();
  asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");
  rec[198] = r;
  __syncthreads();

  const uint64_t payload1 = seed ^ 0xcafebabe00000002ULL;
  asm volatile("st.release.cta.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(payload1) : "memory");
  __syncthreads();
  asm volatile("ld.acquire.cta.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");
  rec[199] = r;
  __syncthreads();

  const uint64_t payload2 = seed ^ 0xcafebabe00000003ULL;
  asm volatile("st.release.gpu.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(payload2) : "memory");
  __syncthreads();
  asm volatile("ld.acquire.gpu.shared.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");
  rec[200] = r;
  __syncthreads();

  const uint64_t payload3 = seed ^ 0xcafebabe00000004ULL;
  asm volatile("st.release.gpu.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(payload3) : "memory");
  __syncthreads();
  asm volatile("ld.acquire.gpu.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");
  rec[201] = r;
  __syncthreads();

  const uint64_t payload4 = seed ^ 0xcafebabe00000005ULL;
  asm volatile("st.release.sys.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(payload4) : "memory");
  __syncthreads();
  asm volatile("ld.acquire.sys.shared.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");
  rec[202] = r;
  __syncthreads();

  const uint64_t payload5 = seed ^ 0xcafebabe00000006ULL;
  asm volatile("st.release.sys.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(payload5) : "memory");
  __syncthreads();
  asm volatile("ld.acquire.sys.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");
  rec[203] = r;
}

#ifdef __CUDACC__
__global__ void eval_kernel(uint64_t* global_scratch, uint64_t* out) {
  __shared__ uint64_t sh_buf[THREADS];
  eval_lane(global_scratch, sh_buf, out);
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;

#ifndef __CUDACC__
  alignas(16) static uint8_t sh_region[THREADS * sizeof(uint64_t) + 4096];
  emu::B.sm = sh_region;
  emu::B.sm_cap = sizeof(sh_region);
  emu::device_shared_addresses(true);
  if (std::strcmp(argv[1], "--null-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), THREADS * sizeof(uint64_t), [&]() {
      if (threadIdx.x == 0) {
        uint64_t r = 0, p = 0;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(r) : "l"(p));
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned") == 0) {
    static uint64_t buf[2] = {0, 0};
    emu::run_grid(dim3(1), dim3(32), THREADS * sizeof(uint64_t), [&]() {
      if (threadIdx.x == 0) {
        uint64_t r = 0;
        uint64_t p = reinterpret_cast<uintptr_t>(buf) + 1;
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(p));
      }
    });
    return 0;
  }
#endif

  std::vector<uint64_t> h_out(N * SLOTS_PER_THREAD, 0);

#ifdef __CUDACC__
  uint64_t *d_scratch = nullptr, *d_out = nullptr;
  const size_t out_bytes = h_out.size() * sizeof(uint64_t);
  if (cudaMalloc(&d_scratch, N * sizeof(uint64_t)) != cudaSuccess ||
      cudaMalloc(&d_out, out_bytes) != cudaSuccess) return 3;
  eval_kernel<<<BLOCKS, THREADS>>>(d_scratch, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost);
  cudaFree(d_scratch);
  cudaFree(d_out);
#else
  std::vector<uint64_t> h_scratch(N, 0);
  emu::run_grid(dim3(BLOCKS), dim3(THREADS), THREADS * sizeof(uint64_t), [&]() {
    eval_lane(h_scratch.data(), reinterpret_cast<uint64_t*>(emu::B.sm), h_out.data());
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(uint64_t);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
