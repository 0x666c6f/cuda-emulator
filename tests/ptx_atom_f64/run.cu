// SPDX-License-Identifier: Apache-2.0
// Non-aliased per-form GB10 & CPU differential verification for PTX-ATOM-F64-01:
// All 114 ptxas sm_121a .global/.shared/.shared::cta atom/red .add.f64 forms
// (75 atom + 39 red) + 6 contended/CTA-handoff slots = 120 Rec128 slots/thread (61,440 B).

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
static constexpr int kSlots = 120;

static EMU_HOST_DEV inline uint64_t d2u(double d) {
  uint64_t u = 0;
  memcpy(&u, &d, 8);
  return u;
}
static EMU_HOST_DEV inline double u2d(uint64_t u) {
  double d = 0.0;
  memcpy(&d, &u, 8);
  return d;
}
static EMU_HOST_DEV inline Rec128 make_rec(uint64_t lo, uint64_t hi) {
  Rec128 r;
  r.lo = lo;
  r.hi = hi;
  return r;
}

// Per-lane IEEE-754 special values (subnormals, signed zeros, RN tie-to-even, Inf, NaN)
static EMU_HOST_DEV inline void lane_inputs(uint32_t t, uint32_t slot, double& init_d, double& add_d) {
  switch (t & 7u) {
    case 0:  // subnormal + subnormal (no FTZ)
      init_d = u2d(0x0000000000000001ULL + (slot & 7u));
      add_d = u2d(0x0000000000000003ULL + (t >> 3));
      break;
    case 1:  // -0.0 + (-0.0) == -0.0
      init_d = u2d(0x8000000000000000ULL);
      add_d = u2d(0x8000000000000000ULL);
      break;
    case 2:  // -0.0 + (+0.0) == +0.0
      init_d = u2d(0x8000000000000000ULL);
      add_d = u2d(0x0000000000000000ULL);
      break;
    case 3:  // RN tie-to-even at 53-bit mantissa boundary
      init_d = u2d(0x3ff0000000000000ULL + (slot & 1u));  // 1.0 or 1.0 + 1 ulp
      add_d = u2d(0x3ca0000000000000ULL);                 // 2^-53 (exact half ulp)
      break;
    case 4:  // +Inf + (-Inf) -> canonical qNaN
      init_d = u2d(0x7ff0000000000000ULL);
      add_d = u2d(0xfff0000000000000ULL);
      break;
    case 5:  // NaN + finite -> canonical qNaN
      init_d = u2d(0x7ff8000000000123ULL);
      add_d = 1.5 + double(slot);
      break;
    case 6:  // -Inf + finite -> -Inf
      init_d = u2d(0xfff0000000000000ULL);
      add_d = 42.0 + double(slot);
      break;
    default:  // exact finite fractional addition
      init_d = -12.375 + double(t) * 0.25;
      add_d = 0.125 * double(slot + 1u);
      break;
  }
}

#define RUN_ATOM_G(SLOT, MN)                                                              \
  do {                                                                                    \
    double init_d, add_d, old_d = 0.0;                                                    \
    lane_inputs(t, (SLOT), init_d, add_d);                                                \
    g_scratch[t] = init_d;                                                                \
    uint64_t gp = reinterpret_cast<uint64_t>(&g_scratch[t]);                              \
    asm volatile(MN " %0, [%1], %2;" : "=d"(old_d) : "l"(gp), "d"(add_d) : "memory");     \
    out[t * kSlots + (SLOT)] = make_rec(d2u(old_d), d2u(g_scratch[t]));                   \
  } while (0)

#define RUN_ATOM_S(SLOT, MN)                                                              \
  do {                                                                                    \
    double init_d, add_d, old_d = 0.0;                                                    \
    lane_inputs(t, (SLOT), init_d, add_d);                                                \
    sm_scratch[t] = init_d;                                                               \
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_scratch[t]));        \
    asm volatile(MN " %0, [%1], %2;" : "=d"(old_d) : "r"(sp), "d"(add_d) : "memory");     \
    out[t * kSlots + (SLOT)] = make_rec(d2u(old_d), d2u(sm_scratch[t]));                  \
  } while (0)

#define RUN_RED_G(SLOT, MN)                                                               \
  do {                                                                                    \
    double init_d, add_d;                                                                 \
    lane_inputs(t, (SLOT), init_d, add_d);                                                \
    g_scratch[t] = init_d;                                                                \
    uint64_t gp = reinterpret_cast<uint64_t>(&g_scratch[t]);                              \
    asm volatile(MN " [%0], %1;" :: "l"(gp), "d"(add_d) : "memory");                      \
    out[t * kSlots + (SLOT)] = make_rec(d2u(init_d), d2u(g_scratch[t]));                  \
  } while (0)

#define RUN_RED_S(SLOT, MN)                                                               \
  do {                                                                                    \
    double init_d, add_d;                                                                 \
    lane_inputs(t, (SLOT), init_d, add_d);                                                \
    sm_scratch[t] = init_d;                                                               \
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_scratch[t]));        \
    asm volatile(MN " [%0], %1;" :: "r"(sp), "d"(add_d) : "memory");                      \
    out[t * kSlots + (SLOT)] = make_rec(d2u(init_d), d2u(sm_scratch[t]));                 \
  } while (0)

struct GlobalState {
  double g_sum_atom;
  double g_sum_red;
  double g_handoff[kThreads];
};

static EMU_HOST_DEV void kernel_body(double* g_scratch, GlobalState* gs, Rec128* out, uint8_t* dyn_smem) {
  const uint32_t t = threadIdx.x;
  if (t >= kThreads) return;
  double* sm_scratch = reinterpret_cast<double*>(dyn_smem);

  // Slots 0..24: 25 .global atom .add.f64 forms
  RUN_ATOM_G(0, "atom.global.add.f64");
  RUN_ATOM_G(1, "atom.relaxed.cta.global.add.f64");
  RUN_ATOM_G(2, "atom.add.relaxed.cta.global.f64");
  RUN_ATOM_G(3, "atom.relaxed.gpu.global.add.f64");
  RUN_ATOM_G(4, "atom.add.relaxed.gpu.global.f64");
  RUN_ATOM_G(5, "atom.relaxed.sys.global.add.f64");
  RUN_ATOM_G(6, "atom.add.relaxed.sys.global.f64");
  RUN_ATOM_G(7, "atom.acquire.cta.global.add.f64");
  RUN_ATOM_G(8, "atom.add.acquire.cta.global.f64");
  RUN_ATOM_G(9, "atom.acquire.gpu.global.add.f64");
  RUN_ATOM_G(10, "atom.add.acquire.gpu.global.f64");
  RUN_ATOM_G(11, "atom.acquire.sys.global.add.f64");
  RUN_ATOM_G(12, "atom.add.acquire.sys.global.f64");
  RUN_ATOM_G(13, "atom.release.cta.global.add.f64");
  RUN_ATOM_G(14, "atom.add.release.cta.global.f64");
  RUN_ATOM_G(15, "atom.release.gpu.global.add.f64");
  RUN_ATOM_G(16, "atom.add.release.gpu.global.f64");
  RUN_ATOM_G(17, "atom.release.sys.global.add.f64");
  RUN_ATOM_G(18, "atom.add.release.sys.global.f64");
  RUN_ATOM_G(19, "atom.acq_rel.cta.global.add.f64");
  RUN_ATOM_G(20, "atom.add.acq_rel.cta.global.f64");
  RUN_ATOM_G(21, "atom.acq_rel.gpu.global.add.f64");
  RUN_ATOM_G(22, "atom.add.acq_rel.gpu.global.f64");
  RUN_ATOM_G(23, "atom.acq_rel.sys.global.add.f64");
  RUN_ATOM_G(24, "atom.add.acq_rel.sys.global.f64");

  // Slots 25..49: 25 .shared atom .add.f64 forms
  RUN_ATOM_S(25, "atom.shared.add.f64");
  RUN_ATOM_S(26, "atom.relaxed.cta.shared.add.f64");
  RUN_ATOM_S(27, "atom.add.relaxed.cta.shared.f64");
  RUN_ATOM_S(28, "atom.relaxed.gpu.shared.add.f64");
  RUN_ATOM_S(29, "atom.add.relaxed.gpu.shared.f64");
  RUN_ATOM_S(30, "atom.relaxed.sys.shared.add.f64");
  RUN_ATOM_S(31, "atom.add.relaxed.sys.shared.f64");
  RUN_ATOM_S(32, "atom.acquire.cta.shared.add.f64");
  RUN_ATOM_S(33, "atom.add.acquire.cta.shared.f64");
  RUN_ATOM_S(34, "atom.acquire.gpu.shared.add.f64");
  RUN_ATOM_S(35, "atom.add.acquire.gpu.shared.f64");
  RUN_ATOM_S(36, "atom.acquire.sys.shared.add.f64");
  RUN_ATOM_S(37, "atom.add.acquire.sys.shared.f64");
  RUN_ATOM_S(38, "atom.release.cta.shared.add.f64");
  RUN_ATOM_S(39, "atom.add.release.cta.shared.f64");
  RUN_ATOM_S(40, "atom.release.gpu.shared.add.f64");
  RUN_ATOM_S(41, "atom.add.release.gpu.shared.f64");
  RUN_ATOM_S(42, "atom.release.sys.shared.add.f64");
  RUN_ATOM_S(43, "atom.add.release.sys.shared.f64");
  RUN_ATOM_S(44, "atom.acq_rel.cta.shared.add.f64");
  RUN_ATOM_S(45, "atom.add.acq_rel.cta.shared.f64");
  RUN_ATOM_S(46, "atom.acq_rel.gpu.shared.add.f64");
  RUN_ATOM_S(47, "atom.add.acq_rel.gpu.shared.f64");
  RUN_ATOM_S(48, "atom.acq_rel.sys.shared.add.f64");
  RUN_ATOM_S(49, "atom.add.acq_rel.sys.shared.f64");

  // Slots 50..74: 25 .shared::cta atom .add.f64 forms
  RUN_ATOM_S(50, "atom.shared::cta.add.f64");
  RUN_ATOM_S(51, "atom.relaxed.cta.shared::cta.add.f64");
  RUN_ATOM_S(52, "atom.add.relaxed.cta.shared::cta.f64");
  RUN_ATOM_S(53, "atom.relaxed.gpu.shared::cta.add.f64");
  RUN_ATOM_S(54, "atom.add.relaxed.gpu.shared::cta.f64");
  RUN_ATOM_S(55, "atom.relaxed.sys.shared::cta.add.f64");
  RUN_ATOM_S(56, "atom.add.relaxed.sys.shared::cta.f64");
  RUN_ATOM_S(57, "atom.acquire.cta.shared::cta.add.f64");
  RUN_ATOM_S(58, "atom.add.acquire.cta.shared::cta.f64");
  RUN_ATOM_S(59, "atom.acquire.gpu.shared::cta.add.f64");
  RUN_ATOM_S(60, "atom.add.acquire.gpu.shared::cta.f64");
  RUN_ATOM_S(61, "atom.acquire.sys.shared::cta.add.f64");
  RUN_ATOM_S(62, "atom.add.acquire.sys.shared::cta.f64");
  RUN_ATOM_S(63, "atom.release.cta.shared::cta.add.f64");
  RUN_ATOM_S(64, "atom.add.release.cta.shared::cta.f64");
  RUN_ATOM_S(65, "atom.release.gpu.shared::cta.add.f64");
  RUN_ATOM_S(66, "atom.add.release.gpu.shared::cta.f64");
  RUN_ATOM_S(67, "atom.release.sys.shared::cta.add.f64");
  RUN_ATOM_S(68, "atom.add.release.sys.shared::cta.f64");
  RUN_ATOM_S(69, "atom.acq_rel.cta.shared::cta.add.f64");
  RUN_ATOM_S(70, "atom.add.acq_rel.cta.shared::cta.f64");
  RUN_ATOM_S(71, "atom.acq_rel.gpu.shared::cta.add.f64");
  RUN_ATOM_S(72, "atom.add.acq_rel.gpu.shared::cta.f64");
  RUN_ATOM_S(73, "atom.acq_rel.sys.shared::cta.add.f64");
  RUN_ATOM_S(74, "atom.add.acq_rel.sys.shared::cta.f64");

  // Slots 75..87: 13 .global red .add.f64 forms
  RUN_RED_G(75, "red.global.add.f64");
  RUN_RED_G(76, "red.relaxed.cta.global.add.f64");
  RUN_RED_G(77, "red.add.relaxed.cta.global.f64");
  RUN_RED_G(78, "red.relaxed.gpu.global.add.f64");
  RUN_RED_G(79, "red.add.relaxed.gpu.global.f64");
  RUN_RED_G(80, "red.relaxed.sys.global.add.f64");
  RUN_RED_G(81, "red.add.relaxed.sys.global.f64");
  RUN_RED_G(82, "red.release.cta.global.add.f64");
  RUN_RED_G(83, "red.add.release.cta.global.f64");
  RUN_RED_G(84, "red.release.gpu.global.add.f64");
  RUN_RED_G(85, "red.add.release.gpu.global.f64");
  RUN_RED_G(86, "red.release.sys.global.add.f64");
  RUN_RED_G(87, "red.add.release.sys.global.f64");

  // Slots 88..100: 13 .shared red .add.f64 forms
  RUN_RED_S(88, "red.shared.add.f64");
  RUN_RED_S(89, "red.relaxed.cta.shared.add.f64");
  RUN_RED_S(90, "red.add.relaxed.cta.shared.f64");
  RUN_RED_S(91, "red.relaxed.gpu.shared.add.f64");
  RUN_RED_S(92, "red.add.relaxed.gpu.shared.f64");
  RUN_RED_S(93, "red.relaxed.sys.shared.add.f64");
  RUN_RED_S(94, "red.add.relaxed.sys.shared.f64");
  RUN_RED_S(95, "red.release.cta.shared.add.f64");
  RUN_RED_S(96, "red.add.release.cta.shared.f64");
  RUN_RED_S(97, "red.release.gpu.shared.add.f64");
  RUN_RED_S(98, "red.add.release.gpu.shared.f64");
  RUN_RED_S(99, "red.release.sys.shared.add.f64");
  RUN_RED_S(100, "red.add.release.sys.shared.f64");

  // Slots 101..113: 13 .shared::cta red .add.f64 forms
  RUN_RED_S(101, "red.shared::cta.add.f64");
  RUN_RED_S(102, "red.relaxed.cta.shared::cta.add.f64");
  RUN_RED_S(103, "red.add.relaxed.cta.shared::cta.f64");
  RUN_RED_S(104, "red.relaxed.gpu.shared::cta.add.f64");
  RUN_RED_S(105, "red.add.relaxed.gpu.shared::cta.f64");
  RUN_RED_S(106, "red.relaxed.sys.shared::cta.add.f64");
  RUN_RED_S(107, "red.add.relaxed.sys.shared::cta.f64");
  RUN_RED_S(108, "red.release.cta.shared::cta.add.f64");
  RUN_RED_S(109, "red.add.release.cta.shared::cta.f64");
  RUN_RED_S(110, "red.release.gpu.shared::cta.add.f64");
  RUN_RED_S(111, "red.add.release.gpu.shared::cta.f64");
  RUN_RED_S(112, "red.release.sys.shared::cta.add.f64");
  RUN_RED_S(113, "red.add.release.sys.shared::cta.f64");

  // Slot 114: Contended 32-lane atom.global.add.f64 (sum 1..32 = 528.0)
  {
    uint64_t gp = reinterpret_cast<uint64_t>(&gs->g_sum_atom);
    double old = 0.0, v = double(t + 1u);
    asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(gp), "d"(v) : "memory");
    __syncthreads();
    out[t * kSlots + 114] = make_rec(d2u(gs->g_sum_atom), d2u(528.0));
    (void)old;
  }

  // Slot 115: Contended 32-lane atom.shared.add.f64 (sum 1..32 = 528.0)
  {
    double* sm_sum = reinterpret_cast<double*>(dyn_smem + 512);
    if (t == 0) *sm_sum = 0.0;
    __syncthreads();
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(sm_sum));
    double old = 0.0, v = double(t + 1u);
    asm volatile("atom.shared.add.f64 %0, [%1], %2;" : "=d"(old) : "r"(sp), "d"(v) : "memory");
    __syncthreads();
    out[t * kSlots + 115] = make_rec(d2u(*sm_sum), d2u(528.0));
    (void)old;
  }

  // Slot 116: Contended 32-lane red.shared::cta.add.f64 (sum 1..32 = 528.0)
  {
    double* sm_red = reinterpret_cast<double*>(dyn_smem + 520);
    if (t == 0) *sm_red = 0.0;
    __syncthreads();
    uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(sm_red));
    double v = double(t + 1u);
    asm volatile("red.shared::cta.add.f64 [%0], %1;" :: "r"(sp), "d"(v) : "memory");
    __syncthreads();
    out[t * kSlots + 116] = make_rec(d2u(*sm_red), d2u(528.0));
  }

  // Slot 117: Contended 32-lane red.global.add.f64 (sum 1..32 = 528.0)
  {
    uint64_t gp = reinterpret_cast<uint64_t>(&gs->g_sum_red);
    double v = double(t + 1u);
    asm volatile("red.global.add.f64 [%0], %1;" :: "l"(gp), "d"(v) : "memory");
    __syncthreads();
    out[t * kSlots + 117] = make_rec(d2u(gs->g_sum_red), d2u(528.0));
  }

  // Slot 118: CTA release/acquire handoff in .shared
  {
    double* sm_ho = reinterpret_cast<double*>(dyn_smem + 768);
    sm_ho[t] = 0.0;
    __syncthreads();
    uint32_t sp_me = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_ho[t]));
    double v_me = 100.0 + double(t);
    asm volatile("red.release.cta.shared.add.f64 [%0], %1;" :: "r"(sp_me), "d"(v_me) : "memory");
    __syncthreads();
    uint32_t peer = t ^ 1u;
    uint32_t sp_peer = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_ho[peer]));
    double old_peer = 0.0, add_peer = 0.5;
    asm volatile("atom.acquire.cta.shared.add.f64 %0, [%1], %2;" : "=d"(old_peer) : "r"(sp_peer), "d"(add_peer) : "memory");
    __syncthreads();
    out[t * kSlots + 118] = make_rec(d2u(old_peer), d2u(sm_ho[peer]));
  }

  // Slot 119: CTA release/acquire handoff in .global
  {
    uint64_t gp_me = reinterpret_cast<uint64_t>(&gs->g_handoff[t]);
    double v_me = 200.0 + double(t);
    asm volatile("red.release.cta.global.add.f64 [%0], %1;" :: "l"(gp_me), "d"(v_me) : "memory");
    __syncthreads();
    uint32_t peer = t ^ 1u;
    uint64_t gp_peer = reinterpret_cast<uint64_t>(&gs->g_handoff[peer]);
    double old_peer = 0.0, add_peer = 0.25;
    asm volatile("atom.acquire.cta.global.add.f64 %0, [%1], %2;" : "=d"(old_peer) : "l"(gp_peer), "d"(add_peer) : "memory");
    __syncthreads();
    out[t * kSlots + 119] = make_rec(d2u(old_peer), d2u(gs->g_handoff[peer]));
  }
}

#ifdef __CUDACC__
__global__ void atom_f64_kernel(double* g_scratch, GlobalState* gs, Rec128* out) {
  extern __shared__ uint8_t dyn_smem[];
  kernel_body(g_scratch, gs, out, dyn_smem);
}
#else
static void run_trap(const char* mode) {
  alignas(64) static uint8_t sm_backing[8192];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  alignas(16) double word[2] = {0.0, 0.0};

  if (strcmp(mode, "--null-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = 0;
      double old = 0.0, v = 1.0;
      asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(v) : "memory");
    });
  } else if (strcmp(mode, "--misaligned-global") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(word) + 4u;
      double old = 0.0, v = 1.0;
      asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(v) : "memory");
    });
  } else if (strcmp(mode, "--misaligned-shared") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(emu::B.sm)) + 4u;
      double old = 0.0, v = 1.0;
      asm volatile("atom.shared.add.f64 %0, [%1], %2;" : "=d"(old) : "r"(sp), "d"(v) : "memory");
    });
  } else if (strcmp(mode, "--oob-shared") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(emu::B.sm)) + 2048u;
      double old = 0.0, v = 1.0;
      asm volatile("atom.shared.add.f64 %0, [%1], %2;" : "=d"(old) : "r"(sp), "d"(v) : "memory");
    });
  } else if (strcmp(mode, "--global-on-shared") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      uint64_t p = reinterpret_cast<uint64_t>(emu::B.sm);
      double old = 0.0, v = 1.0;
      asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(v) : "memory");
    });
  } else if (strcmp(mode, "--global-on-const") == 0) {
    emu::run_grid(dim3(1), dim3(32), 2048, [&]() {
      if (threadIdx.x != 0) return;
      ::emu::ptx::Region c_reg(::emu::ptx::Space::constant, word, sizeof(word), 0x2000ULL);
      uint64_t p = reinterpret_cast<uint64_t>(word);
      double old = 0.0, v = 1.0;
      asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(v) : "memory");
    });
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode);
    exit(2);
  }
}
#endif

int main(int argc, char** argv) {
  GlobalState host_gs = {};
#ifndef __CUDACC__
  if (argc >= 2 && strncmp(argv[1], "--", 2) == 0) {
    run_trap(argv[1]);
    return 0;
  }
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  alignas(64) static uint8_t sm_backing[8192];
  emu::B.sm = sm_backing;
  emu::B.sm_cap = sizeof(sm_backing);
  alignas(16) double g_scratch[kThreads] = {};
  alignas(16) Rec128 out[kThreads * kSlots] = {};
  emu::run_grid(dim3(1), dim3(kThreads), 2048, [&]() {
    kernel_body(g_scratch, &host_gs, out, reinterpret_cast<uint8_t*>(emu::B.sm));
  });
#else
  const char* out_path = (argc >= 2) ? argv[1] : "out.bin";
  double* d_scratch = nullptr;
  GlobalState* d_gs = nullptr;
  Rec128* d_out = nullptr;
  if (cudaMalloc(&d_scratch, sizeof(double) * kThreads) != cudaSuccess ||
      cudaMalloc(&d_gs, sizeof(GlobalState)) != cudaSuccess ||
      cudaMalloc(&d_out, sizeof(Rec128) * kThreads * kSlots) != cudaSuccess) {
    fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }
  cudaMemset(d_scratch, 0, sizeof(double) * kThreads);
  cudaMemcpy(d_gs, &host_gs, sizeof(GlobalState), cudaMemcpyHostToDevice);
  cudaMemset(d_out, 0, sizeof(Rec128) * kThreads * kSlots);
  atom_f64_kernel<<<1, kThreads, 2048>>>(d_scratch, d_gs, d_out);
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
