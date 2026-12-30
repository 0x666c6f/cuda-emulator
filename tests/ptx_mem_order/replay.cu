// SPDX-License-Identifier: Apache-2.0
// Bit-exact GB10 vs CPU emulator replay for all 396 sm_121a PTX ISA 9.5 Section 9.7.8 memory-ordered ld/st forms.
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

constexpr int BLOCKS = 4;
constexpr int THREADS = 64;
constexpr int N = BLOCKS * THREADS;

EMU_HD uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

EMU_DEV void eval_lane(uint64_t* global_scratch, uint64_t* sh_buf, uint64_t* out) {
  const int tid = int(threadIdx.x);
  const int gid = int(blockIdx.x * blockDim.x + threadIdx.x);
  const uint64_t seed = splitmix64(uint64_t(gid + 1));
  const uint64_t gl_addr = reinterpret_cast<uintptr_t>(&global_scratch[gid]);
  const uint32_t sh_addr = uint32_t(__cvta_generic_to_shared(&sh_buf[tid]));
  uint64_t acc = 0;
  { uint16_t v = uint16_t(seed + 0u), r = 0; asm volatile("st.relaxed.cta.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (0); }
  { uint16_t v = uint16_t(seed + 1u), r = 0; asm volatile("st.relaxed.cta.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (7); }
  { uint16_t v = uint16_t(seed + 2u), r = 0; asm volatile("st.relaxed.cta.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (14); }
  { uint32_t v = uint32_t(seed ^ 3668339987u), r = 0; asm volatile("st.relaxed.cta.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (1); }
  { uint32_t v = uint32_t(seed ^ 2027808452u), r = 0; asm volatile("st.relaxed.cta.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (12); }
  { uint32_t v = uint32_t(seed ^ 387276917u), r = 0; asm volatile("st.relaxed.cta.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (23); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 6u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.cta.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.cta.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 6018027440424182931ULL, r = 0; asm volatile("st.relaxed.cta.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 17418742259747381416ULL, r = 0; asm volatile("st.relaxed.cta.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 10372713005361028285ULL, r = 0; asm volatile("st.relaxed.cta.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 10ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.cta.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.cta.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 11u), r = 0; asm volatile("st.release.cta.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (29); }
  { uint16_t v = uint16_t(seed + 12u), r = 0; asm volatile("st.release.cta.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (36); }
  { uint16_t v = uint16_t(seed + 13u), r = 0; asm volatile("st.release.cta.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (43); }
  { uint32_t v = uint32_t(seed ^ 2802362286u), r = 0; asm volatile("st.release.cta.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (26); }
  { uint32_t v = uint32_t(seed ^ 1161830751u), r = 0; asm volatile("st.release.cta.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (5); }
  { uint32_t v = uint32_t(seed ^ 3816266512u), r = 0; asm volatile("st.release.cta.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (16); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 17u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.cta.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.cta.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 2298681937012504954ULL, r = 0; asm volatile("st.release.cta.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 13699396756335703439ULL, r = 0; asm volatile("st.release.cta.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 6653367501949350308ULL, r = 0; asm volatile("st.release.cta.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 21ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.cta.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.cta.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 22u), r = 0; asm volatile("st.relaxed.cta.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (10); }
  { uint16_t v = uint16_t(seed + 23u), r = 0; asm volatile("st.relaxed.cta.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (17); }
  { uint16_t v = uint16_t(seed + 24u), r = 0; asm volatile("st.relaxed.cta.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (24); }
  { uint32_t v = uint32_t(seed ^ 1936384585u), r = 0; asm volatile("st.relaxed.cta.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (19); }
  { uint32_t v = uint32_t(seed ^ 295853050u), r = 0; asm volatile("st.relaxed.cta.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (30); }
  { uint32_t v = uint32_t(seed ^ 2950288811u), r = 0; asm volatile("st.relaxed.cta.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (9); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 28u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.cta.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.cta.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 17026080507310378593ULL, r = 0; asm volatile("st.relaxed.cta.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 9980051252924025462ULL, r = 0; asm volatile("st.relaxed.cta.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 2934021998537672331ULL, r = 0; asm volatile("st.relaxed.cta.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 32ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.cta.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.cta.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 33u), r = 0; asm volatile("st.release.cta.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (39); }
  { uint16_t v = uint16_t(seed + 34u), r = 0; asm volatile("st.release.cta.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (46); }
  { uint16_t v = uint16_t(seed + 35u), r = 0; asm volatile("st.release.cta.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (5); }
  { uint32_t v = uint32_t(seed ^ 1070406884u), r = 0; asm volatile("st.release.cta.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (12); }
  { uint32_t v = uint32_t(seed ^ 3724842645u), r = 0; asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (23); }
  { uint32_t v = uint32_t(seed ^ 2084311110u), r = 0; asm volatile("st.release.cta.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (2); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 39u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.cta.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.cta.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 13306735003898700616ULL, r = 0; asm volatile("st.release.cta.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 6260705749512347485ULL, r = 0; asm volatile("st.release.cta.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 17661420568835545970ULL, r = 0; asm volatile("st.release.cta.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 43ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.cta.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.cta.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 44u), r = 0; asm volatile("st.relaxed.cta.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (20); }
  { uint16_t v = uint16_t(seed + 45u), r = 0; asm volatile("st.relaxed.cta.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (27); }
  { uint16_t v = uint16_t(seed + 46u), r = 0; asm volatile("st.relaxed.cta.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (34); }
  { uint32_t v = uint32_t(seed ^ 204429183u), r = 0; asm volatile("st.relaxed.cta.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (5); }
  { uint32_t v = uint32_t(seed ^ 2858864944u), r = 0; asm volatile("st.relaxed.cta.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (16); }
  { uint32_t v = uint32_t(seed ^ 1218333409u), r = 0; asm volatile("st.relaxed.cta.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (27); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 50u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.cta.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 9587389500487022639ULL, r = 0; asm volatile("st.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 2541360246100669508ULL, r = 0; asm volatile("st.relaxed.cta.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 13942075065423867993ULL, r = 0; asm volatile("st.relaxed.cta.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 54ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.cta.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.cta.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 55u), r = 0; asm volatile("st.release.cta.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (1); }
  { uint16_t v = uint16_t(seed + 56u), r = 0; asm volatile("st.release.cta.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (8); }
  { uint16_t v = uint16_t(seed + 57u), r = 0; asm volatile("st.release.cta.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (15); }
  { uint32_t v = uint32_t(seed ^ 3633418778u), r = 0; asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (30); }
  { uint32_t v = uint32_t(seed ^ 1992887243u), r = 0; asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (9); }
  { uint32_t v = uint32_t(seed ^ 352355708u), r = 0; asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (20); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 61u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.cta.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.cta.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 5868043997075344662ULL, r = 0; asm volatile("st.release.cta.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 17268758816398543147ULL, r = 0; asm volatile("st.release.cta.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 10222729562012190016ULL, r = 0; asm volatile("st.release.cta.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.cta.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 65ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.cta.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.cta.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 66u), r = 0; asm volatile("st.relaxed.gpu.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (30); }
  { uint16_t v = uint16_t(seed + 67u), r = 0; asm volatile("st.relaxed.gpu.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (37); }
  { uint16_t v = uint16_t(seed + 68u), r = 0; asm volatile("st.relaxed.gpu.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (44); }
  { uint32_t v = uint32_t(seed ^ 2767441077u), r = 0; asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (23); }
  { uint32_t v = uint32_t(seed ^ 1126909542u), r = 0; asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (2); }
  { uint32_t v = uint32_t(seed ^ 3781345303u), r = 0; asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (13); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 72u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 2148698493663666685ULL, r = 0; asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 13549413312986865170ULL, r = 0; asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 6503384058600512039ULL, r = 0; asm volatile("st.relaxed.gpu.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 76ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.gpu.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.gpu.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 77u), r = 0; asm volatile("st.release.gpu.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (11); }
  { uint16_t v = uint16_t(seed + 78u), r = 0; asm volatile("st.release.gpu.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (18); }
  { uint16_t v = uint16_t(seed + 79u), r = 0; asm volatile("st.release.gpu.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (25); }
  { uint32_t v = uint32_t(seed ^ 1901463376u), r = 0; asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (16); }
  { uint32_t v = uint32_t(seed ^ 260931841u), r = 0; asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (27); }
  { uint32_t v = uint32_t(seed ^ 2915367602u), r = 0; asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (6); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 83u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.gpu.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.gpu.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 16876097063961540324ULL, r = 0; asm volatile("st.release.gpu.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 9830067809575187193ULL, r = 0; asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 2784038555188834062ULL, r = 0; asm volatile("st.release.gpu.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 87ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.gpu.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.gpu.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 88u), r = 0; asm volatile("st.relaxed.gpu.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (40); }
  { uint16_t v = uint16_t(seed + 89u), r = 0; asm volatile("st.relaxed.gpu.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (47); }
  { uint16_t v = uint16_t(seed + 90u), r = 0; asm volatile("st.relaxed.gpu.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (6); }
  { uint32_t v = uint32_t(seed ^ 1035485675u), r = 0; asm volatile("st.relaxed.gpu.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (9); }
  { uint32_t v = uint32_t(seed ^ 3689921436u), r = 0; asm volatile("st.relaxed.gpu.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (20); }
  { uint32_t v = uint32_t(seed ^ 2049389901u), r = 0; asm volatile("st.relaxed.gpu.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (31); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 94u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.gpu.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.gpu.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 13156751560549862347ULL, r = 0; asm volatile("st.relaxed.gpu.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 6110722306163509216ULL, r = 0; asm volatile("st.relaxed.gpu.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 17511437125486707701ULL, r = 0; asm volatile("st.relaxed.gpu.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 98ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.gpu.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.gpu.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 99u), r = 0; asm volatile("st.release.gpu.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (21); }
  { uint16_t v = uint16_t(seed + 100u), r = 0; asm volatile("st.release.gpu.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (28); }
  { uint16_t v = uint16_t(seed + 101u), r = 0; asm volatile("st.release.gpu.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (35); }
  { uint32_t v = uint32_t(seed ^ 169507974u), r = 0; asm volatile("st.release.gpu.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (2); }
  { uint32_t v = uint32_t(seed ^ 2823943735u), r = 0; asm volatile("st.release.gpu.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (13); }
  { uint32_t v = uint32_t(seed ^ 1183412200u), r = 0; asm volatile("st.release.gpu.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (24); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 105u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.gpu.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.gpu.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 9437406057138184370ULL, r = 0; asm volatile("st.release.gpu.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 2391376802751831239ULL, r = 0; asm volatile("st.release.gpu.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 13792091622075029724ULL, r = 0; asm volatile("st.release.gpu.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 109ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.gpu.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.gpu.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 110u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (2); }
  { uint16_t v = uint16_t(seed + 111u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (9); }
  { uint16_t v = uint16_t(seed + 112u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (16); }
  { uint32_t v = uint32_t(seed ^ 3598497569u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (27); }
  { uint32_t v = uint32_t(seed ^ 1957966034u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (6); }
  { uint32_t v = uint32_t(seed ^ 317434499u), r = 0; asm volatile("st.relaxed.gpu.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (17); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 116u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.gpu.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 5718060553726506393ULL, r = 0; asm volatile("st.relaxed.gpu.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 17118775373049704878ULL, r = 0; asm volatile("st.relaxed.gpu.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 10072746118663351747ULL, r = 0; asm volatile("st.relaxed.gpu.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 120ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.gpu.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.gpu.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 121u), r = 0; asm volatile("st.release.gpu.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (31); }
  { uint16_t v = uint16_t(seed + 122u), r = 0; asm volatile("st.release.gpu.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (38); }
  { uint16_t v = uint16_t(seed + 123u), r = 0; asm volatile("st.release.gpu.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (45); }
  { uint32_t v = uint32_t(seed ^ 2732519868u), r = 0; asm volatile("st.release.gpu.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (20); }
  { uint32_t v = uint32_t(seed ^ 1091988333u), r = 0; asm volatile("st.release.gpu.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (31); }
  { uint32_t v = uint32_t(seed ^ 3746424094u), r = 0; asm volatile("st.release.gpu.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (10); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 127u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.gpu.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 1998715050314828416ULL, r = 0; asm volatile("st.release.gpu.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 13399429869638026901ULL, r = 0; asm volatile("st.release.gpu.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 6353400615251673770ULL, r = 0; asm volatile("st.release.gpu.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 131ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.gpu.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.gpu.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 132u), r = 0; asm volatile("st.relaxed.sys.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (12); }
  { uint16_t v = uint16_t(seed + 133u), r = 0; asm volatile("st.relaxed.sys.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (19); }
  { uint16_t v = uint16_t(seed + 134u), r = 0; asm volatile("st.relaxed.sys.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (26); }
  { uint32_t v = uint32_t(seed ^ 1866542167u), r = 0; asm volatile("st.relaxed.sys.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (13); }
  { uint32_t v = uint32_t(seed ^ 226010632u), r = 0; asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (24); }
  { uint32_t v = uint32_t(seed ^ 2880446393u), r = 0; asm volatile("st.relaxed.sys.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (3); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 138u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 16726113620612702055ULL, r = 0; asm volatile("st.relaxed.sys.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 9680084366226348924ULL, r = 0; asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 2634055111839995793ULL, r = 0; asm volatile("st.relaxed.sys.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 142ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.sys.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.sys.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 143u), r = 0; asm volatile("st.release.sys.global.b16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.global.b16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (41); }
  { uint16_t v = uint16_t(seed + 144u), r = 0; asm volatile("st.release.sys.global.u16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.global.u16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (0); }
  { uint16_t v = uint16_t(seed + 145u), r = 0; asm volatile("st.release.sys.global.s16 [%0], %1;" :: "l"(gl_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.global.s16 %0, [%1];" : "=h"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (7); }
  { uint32_t v = uint32_t(seed ^ 1000564466u), r = 0; asm volatile("st.release.sys.global.b32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (6); }
  { uint32_t v = uint32_t(seed ^ 3655000227u), r = 0; asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (17); }
  { uint32_t v = uint32_t(seed ^ 2014468692u), r = 0; asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(gl_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(r) : "l"(gl_addr) : "memory"); acc ^= uint64_t(r) << (28); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 149u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.sys.global.f32 [%0], %1;" :: "l"(gl_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.sys.global.f32 %0, [%1];" : "=f"(rf) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 13006768117201024078ULL, r = 0; asm volatile("st.release.sys.global.b64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 5960738862814670947ULL, r = 0; asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 17361453682137869432ULL, r = 0; asm volatile("st.release.sys.global.s64 [%0], %1;" :: "l"(gl_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.global.s64 %0, [%1];" : "=l"(r) : "l"(gl_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 153ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.sys.global.f64 [%0], %1;" :: "l"(gl_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.sys.global.f64 %0, [%1];" : "=d"(rd) : "l"(gl_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 154u), r = 0; asm volatile("st.relaxed.sys.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (22); }
  { uint16_t v = uint16_t(seed + 155u), r = 0; asm volatile("st.relaxed.sys.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (29); }
  { uint16_t v = uint16_t(seed + 156u), r = 0; asm volatile("st.relaxed.sys.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (36); }
  { uint32_t v = uint32_t(seed ^ 134586765u), r = 0; asm volatile("st.relaxed.sys.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (31); }
  { uint32_t v = uint32_t(seed ^ 2789022526u), r = 0; asm volatile("st.relaxed.sys.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (10); }
  { uint32_t v = uint32_t(seed ^ 1148490991u), r = 0; asm volatile("st.relaxed.sys.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (21); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 160u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.sys.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.sys.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 9287422613789346101ULL, r = 0; asm volatile("st.relaxed.sys.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 2241393359402992970ULL, r = 0; asm volatile("st.relaxed.sys.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 13642108178726191455ULL, r = 0; asm volatile("st.relaxed.sys.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 164ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.sys.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.sys.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 165u), r = 0; asm volatile("st.release.sys.shared.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (3); }
  { uint16_t v = uint16_t(seed + 166u), r = 0; asm volatile("st.release.sys.shared.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (10); }
  { uint16_t v = uint16_t(seed + 167u), r = 0; asm volatile("st.release.sys.shared.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (17); }
  { uint32_t v = uint32_t(seed ^ 3563576360u), r = 0; asm volatile("st.release.sys.shared.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (24); }
  { uint32_t v = uint32_t(seed ^ 1923044825u), r = 0; asm volatile("st.release.sys.shared.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (3); }
  { uint32_t v = uint32_t(seed ^ 282513290u), r = 0; asm volatile("st.release.sys.shared.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (14); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 171u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.sys.shared.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.sys.shared.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 5568077110377668124ULL, r = 0; asm volatile("st.release.sys.shared.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 16968791929700866609ULL, r = 0; asm volatile("st.release.sys.shared.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 9922762675314513478ULL, r = 0; asm volatile("st.release.sys.shared.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 175ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.sys.shared.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.sys.shared.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 176u), r = 0; asm volatile("st.relaxed.sys.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (32); }
  { uint16_t v = uint16_t(seed + 177u), r = 0; asm volatile("st.relaxed.sys.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (39); }
  { uint16_t v = uint16_t(seed + 178u), r = 0; asm volatile("st.relaxed.sys.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (46); }
  { uint32_t v = uint32_t(seed ^ 2697598659u), r = 0; asm volatile("st.relaxed.sys.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (17); }
  { uint32_t v = uint32_t(seed ^ 1057067124u), r = 0; asm volatile("st.relaxed.sys.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (28); }
  { uint32_t v = uint32_t(seed ^ 3711502885u), r = 0; asm volatile("st.relaxed.sys.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (7); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 182u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.relaxed.sys.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 1848731606965990147ULL, r = 0; asm volatile("st.relaxed.sys.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 13249446426289188632ULL, r = 0; asm volatile("st.relaxed.sys.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 6203417171902835501ULL, r = 0; asm volatile("st.relaxed.sys.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 186ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.relaxed.sys.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.relaxed.sys.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  { uint16_t v = uint16_t(seed + 187u), r = 0; asm volatile("st.release.sys.shared::cta.b16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.b16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (13); }
  { uint16_t v = uint16_t(seed + 188u), r = 0; asm volatile("st.release.sys.shared::cta.u16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.u16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (20); }
  { uint16_t v = uint16_t(seed + 189u), r = 0; asm volatile("st.release.sys.shared::cta.s16 [%0], %1;" :: "r"(sh_addr), "h"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.s16 %0, [%1];" : "=h"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (27); }
  { uint32_t v = uint32_t(seed ^ 1831620958u), r = 0; asm volatile("st.release.sys.shared::cta.b32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.b32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (10); }
  { uint32_t v = uint32_t(seed ^ 191089423u), r = 0; asm volatile("st.release.sys.shared::cta.u32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (21); }
  { uint32_t v = uint32_t(seed ^ 2845525184u), r = 0; asm volatile("st.release.sys.shared::cta.s32 [%0], %1;" :: "r"(sh_addr), "r"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.s32 %0, [%1];" : "=r"(r) : "r"(sh_addr) : "memory"); acc ^= uint64_t(r) << (0); }
  { uint32_t vb = uint32_t(seed ^ 0x7FC00001u ^ 193u), rb = 0; float vf = 0.0f, rf = 0.0f; std::memcpy(&vf, &vb, 4); asm volatile("st.release.sys.shared::cta.f32 [%0], %1;" :: "r"(sh_addr), "f"(vf) : "memory"); asm volatile("ld.acquire.sys.shared::cta.f32 %0, [%1];" : "=f"(rf) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rf, 4); acc ^= uint64_t(rb) << 17; }
  { uint64_t v = seed ^ 16576130177263863786ULL, r = 0; asm volatile("st.release.sys.shared::cta.b64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.b64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 9530100922877510655ULL, r = 0; asm volatile("st.release.sys.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t v = seed ^ 2484071668491157524ULL, r = 0; asm volatile("st.release.sys.shared::cta.s64 [%0], %1;" :: "r"(sh_addr), "l"(v) : "memory"); asm volatile("ld.acquire.sys.shared::cta.s64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory"); acc ^= r; }
  { uint64_t vb = seed ^ 0x7FF8000000000001ULL ^ 197ULL, rb = 0; double vd = 0.0, rd = 0.0; std::memcpy(&vd, &vb, 8); asm volatile("st.release.sys.shared::cta.f64 [%0], %1;" :: "r"(sh_addr), "d"(vd) : "memory"); asm volatile("ld.acquire.sys.shared::cta.f64 %0, [%1];" : "=d"(rd) : "r"(sh_addr) : "memory"); std::memcpy(&rb, &rd, 8); acc ^= rb; }
  // Cross-lane release/acquire handoff through shared memory across __syncthreads()
  const uint32_t peer_sh = uint32_t(__cvta_generic_to_shared(&sh_buf[tid ^ 1]));
  asm volatile("st.release.cta.shared::cta.u64 [%0], %1;" :: "r"(sh_addr), "l"(acc) : "memory");
  __syncthreads();
  uint64_t peer_val = 0;
  asm volatile("ld.acquire.cta.shared::cta.u64 %0, [%1];" : "=l"(peer_val) : "r"(peer_sh) : "memory");
  out[gid] = acc ^ (peer_val * 0x9e3779b97f4a7c15ULL);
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
  alignas(128) static thread_local uint64_t shared_storage[2048];
  emu::shared_region(shared_storage, sizeof(shared_storage));
  if (std::strcmp(argv[1], "--null-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        uint32_t r = 0; uint64_t p = 0;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(p));
      }
    });
    return 0;
  }
  if (std::strcmp(argv[1], "--misaligned") == 0) {
    uint64_t buf[2] = {0, 0};
    emu::run_grid(dim3(1), dim3(32), 0, [&]() {
      if (threadIdx.x == 0) {
        uint64_t r = 0; uint64_t p = reinterpret_cast<uintptr_t>(buf) + 1;
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(r) : "l"(p));
      }
    });
    return 0;
  }
#endif

  std::vector<uint64_t> h_out(N, 0);

#ifdef __CUDACC__
  uint64_t *d_scratch = nullptr, *d_out = nullptr;
  if (cudaMalloc(&d_scratch, N * sizeof(uint64_t)) != cudaSuccess ||
      cudaMalloc(&d_out, N * sizeof(uint64_t)) != cudaSuccess) return 3;
  eval_kernel<<<BLOCKS, THREADS>>>(d_scratch, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_out.data(), d_out, N * sizeof(uint64_t), cudaMemcpyDeviceToHost);
  cudaFree(d_scratch); cudaFree(d_out);
#else
  std::vector<uint64_t> h_scratch(N, 0);
  emu::run_grid(dim3(BLOCKS), dim3(THREADS), THREADS * sizeof(uint64_t), [&]() {
    eval_lane(h_scratch.data(), shared_storage, h_out.data());
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_out.size() * sizeof(uint64_t);
  if (std::fwrite(h_out.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return 0;
}
