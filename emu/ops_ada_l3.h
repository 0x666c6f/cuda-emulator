/* ops_ada_l3.h: opt-in Ada Lovelace (sm_89, RTX 4060 Ti, CUDA 13.5) Layer 3 models:
 *   Part A: partial-mask warp collectives, width < 32, 64-bit shuffles, __activemask, __match_*, __fns
 *   Part B: movmatrix.sync.aligned.m8n8.trans.b16
 *   Part C: cp.async src-size zero-fill, .ca/.cg validation, wait_all, Ampere mbarrier
 *   Part D: u32/i32/u64/i64 atomics, float global-FTZ vs shared-non-FTZ atomicAdd, half2/bf162, scopes
 *   Part E: dp2a.{lo,hi}, vabsdiff/vmax/vmin/vset SIMD, named barriers (bar.sync/bar.arrive id 0..15)
 *   Part F: 3D block launch wrapper (zero ABI bump; Fiber::tid and Block::dims are already uint3/dim3)
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Outside API 1. Leaves emu/api.h, emu/cuda_emu.{h,cpp}, emu/cuda_builtins.h, and emu/ops_ada.h unchanged.
 * Pure functional CPU models verified against sm_89 silicon captures; does not model GPU cache timing or
 * cross-block memory ordering beyond single-threaded fiber scheduling. */
#ifndef CUDA_EMU_OPS_ADA_L3_H
#define CUDA_EMU_OPS_ADA_L3_H

#include <stdint.h>
#include <string.h>

#include <functional>
#include <vector>

#include "cuda_emu.h"
#include "ops_ada.h"

namespace emu {
namespace ops_ada_l3 {

enum CachePolicy { CA = 0, CG = 1 };
enum MemScope { CTA = 0, GPU = 1, SYS = 2 };

namespace detail {

inline void check_warp_mask(uint32_t active_mask, uint32_t mask) {
  if (mask == 0u || (mask & ~active_mask) != 0u) stop("inactive lanes in mask");
}

inline void check_width(uint32_t width) {
  if (width != 2u && width != 4u && width != 8u && width != 16u && width != 32u) stop("invalid shuffle width");
}

inline uint32_t shfl_lane_read(uint32_t mask, const uint32_t vals[32], uint32_t src) {
  // Captured on sm_89: SHFL.BFLY reading an inactive lane outside mask returns 0.
  return (src < 32u && ((mask >> src) & 1u) != 0u) ? vals[src] : 0u;
}

enum ShflKind { SHFL_IDX = 0, SHFL_UP = 1, SHFL_DOWN = 2, SHFL_XOR = 3 };

inline uint32_t shfl_src(ShflKind kind, uint32_t lane, uint32_t param, uint32_t width, bool* in_bounds = nullptr) {
  const uint32_t seg = lane & ~(width - 1u);
  const uint32_t max_lane = seg | (width - 1u);
  bool ok = true;
  uint32_t src = lane;
  if (kind == SHFL_IDX) {
    src = seg | (param & (width - 1u));
  } else if (kind == SHFL_UP) {
    // Verified on sm_89 (probe_l3_deep): UP/DOWN mask delta by 31, NOT (width - 1).
    const uint32_t d = param & 31u;
    ok = (lane >= seg + d);
    src = ok ? (lane - d) : lane;
  } else if (kind == SHFL_DOWN) {
    const uint32_t d = param & 31u;
    ok = (lane + d <= max_lane);
    src = ok ? (lane + d) : lane;
  } else {
    // Exact PTX shfl.sync.bfly rule verified on sm_89: src <= maxLane reads src (p=1, 0 if inactive); else keeps self (p=0).
    const uint32_t cand = lane ^ (param & 31u);
    ok = (cand <= max_lane);
    src = ok ? cand : lane;
  }
  if (in_bounds) *in_bounds = ok;
  return src;
}

template <ShflKind KIND>
inline void shfl_mask_u32_impl(uint32_t active_mask, uint32_t mask, const uint32_t vals[32],
                               const uint32_t params[32], uint32_t width, uint32_t out[32],
                               bool pred_out[32] = nullptr) {
  check_warp_mask(active_mask, mask);
  check_width(width);
  for (uint32_t i = 0u; i < 32u; ++i) {
    if (((mask >> i) & 1u) == 0u) {
      out[i] = 0u;
      if (pred_out) pred_out[i] = false;
      continue;
    }
    bool ok = false;
    const uint32_t src = shfl_src(KIND, i, params[i], width, &ok);
    out[i] = shfl_lane_read(mask, vals, src);
    if (pred_out) pred_out[i] = ok;
  }
}

template <ShflKind KIND>
inline void shfl_mask_u64_impl(uint32_t active_mask, uint32_t mask, const uint64_t vals[32],
                               const uint32_t params[32], uint32_t width, uint64_t out[32]) {
  check_warp_mask(active_mask, mask);
  check_width(width);
  for (uint32_t i = 0u; i < 32u; ++i) {
    if (((mask >> i) & 1u) == 0u) { out[i] = 0ull; continue; }
    const uint32_t src = shfl_src(KIND, i, params[i], width);
    out[i] = (src < 32u && ((mask >> src) & 1u) != 0u) ? vals[src] : 0ull;
  }
}

template <ShflKind KIND>
inline void shfl_u64_warp(Lane* const l[32]) {
  for (uint32_t i = 0u; i < 32u; ++i) {
    const uint32_t p = l[i]->in[2], w = l[i]->in[3];
    if (w != l[0]->in[3] || (KIND != SHFL_IDX && p != l[0]->in[2]))
      stop("64-bit shuffle lanes disagree on parameters");
    const uint32_t idx = shfl_src(KIND, i, p, w);
    l[i]->out[0] = l[idx]->in[0];
    l[i]->out[1] = l[idx]->in[1];
  }
}

template <ShflKind KIND>
inline uint64_t shfl_u64_full_impl(uint32_t mask, uint64_t v, uint32_t param, uint32_t width) {
  if (mask != 0xFFFFFFFFu) stop("inactive lanes in mask");
  check_width(width);
  const uint32_t in[4] = {static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32), param, width};
  const Lane& r = warp_op(shfl_u64_warp<KIND>, in, 4u);
  return static_cast<uint64_t>(r.out[0]) | (static_cast<uint64_t>(r.out[1]) << 32);
}

inline void fill_uniform_params(uint32_t param, uint32_t out[32]) {
  for (uint32_t i = 0u; i < 32u; ++i) out[i] = param;
}

inline void movmatrix_b16_warp(Lane* const l[32]) {
  for (uint32_t i = 0u; i < 32u; ++i) {
    const uint32_t c = i / 4u, r0 = 2u * (i % 4u), r1 = r0 + 1u;
    const uint32_t sh = 16u * (c & 1u);
    const uint32_t lo = (l[r0 * 4u + (c / 2u)]->in[0] >> sh) & 0xFFFFu;
    const uint32_t hi = (l[r1 * 4u + (c / 2u)]->in[0] >> sh) & 0xFFFFu;
    l[i]->out[0] = lo | (hi << 16);
  }
}

struct PendingCopy {
  void* dst = nullptr;
  const void* src = nullptr;
  uint32_t bytes = 0u;
  uint32_t src_size = 0u;
  const Fiber* owner = nullptr;
  uint64_t* bound_bar = nullptr;
  uint64_t bound_phase = 0ull;
};

struct MBarSlot {
  uint64_t* addr = nullptr;
  uint32_t expected = 0u;
  uint32_t next_expected = 0u;
  uint32_t arrived = 0u;
  uint64_t phase = 0ull;
};

struct L3State {
  std::vector<PendingCopy> copies;
  std::vector<MBarSlot> mbars;
  dim3 dim3d = dim3(1u, 1u, 1u);
  bool in_3d = false;
};

inline L3State& state() {
  static thread_local L3State s;
  return s;
}

inline void materialize_copy(const PendingCopy& c) {
  if (races_store) races_store(c.dst, c.bytes);
  if (c.src_size > 0u) memcpy(c.dst, c.src, c.src_size);
  if (c.src_size < c.bytes) memset(static_cast<uint8_t*>(c.dst) + c.src_size, 0x00, c.bytes - c.src_size);
}

inline uint32_t mbar_state_word(const MBarSlot& s) {
  // Exact sm_89 mbarrier state encoding (probe_l3_deep + e_mbar_pending_cnt):
  // bit 31 = phase parity, low 31 bits = 0x80000000 - remaining arrivals.
  const uint32_t rem = (s.expected >= s.arrived) ? (s.expected - s.arrived) : 0u;
  return (static_cast<uint32_t>(s.phase & 1ull) << 31) | ((0x80000000u - rem) & 0x7FFFFFFFu);
}

inline void mbar_write(const MBarSlot& s) {
  const uint32_t lo = 0x40000000u - s.next_expected;
  *s.addr = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(mbar_state_word(s)) << 32);
}

inline MBarSlot* find_mbar(const uint64_t* bar) {
  for (MBarSlot& s : state().mbars)
    if (s.addr == bar) return &s;
  return nullptr;
}

inline int mem_order(MemScope scope) {
  return scope == SYS ? __ATOMIC_SEQ_CST : (scope == GPU ? __ATOMIC_ACQ_REL : __ATOMIC_RELAXED);
}

inline int load_order(MemScope scope) {
  return scope == SYS ? __ATOMIC_SEQ_CST : (scope == GPU ? __ATOMIC_ACQUIRE : __ATOMIC_RELAXED);
}

template <class T>
inline bool check_atomic(const T* ptr, MemScope scope, const char* what) {
  const auto& b = B;
  if (!b.cur || b.cur->state != RUN) stop(what);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if (!ptr || (addr & (alignof(T) - 1u)) != 0u) stop(what);
  const uintptr_t weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (addr - weights < b.weight_bytes || weights - addr < sizeof(T)))
    stop("atomic to read-only weights");
  if (b.sm_cap) {
    const uintptr_t sm_base = reinterpret_cast<uintptr_t>(b.sm);
    const uintptr_t off = addr - sm_base;
    if (off < b.sm_cap) {
      if (off + sizeof(T) > b.sm_size) stop(what);
      if (scope == SYS) stop("scope SYS invalid on shared memory");
      return true;
    }
  }
  return false;
}

template <class Acc, class A, class B>
inline Acc dp2a_eval(uint32_t a, uint32_t b, Acc c, bool hi) {
  const A a0 = static_cast<A>(static_cast<uint16_t>(a & 0xFFFFu));
  const A a1 = static_cast<A>(static_cast<uint16_t>(a >> 16));
  const uint32_t bs = hi ? (b >> 16) : b;
  const B b0 = static_cast<B>(static_cast<uint8_t>(bs & 0xFFu));
  const B b1 = static_cast<B>(static_cast<uint8_t>((bs >> 8) & 0xFFu));
  return static_cast<Acc>(static_cast<int64_t>(a0) * static_cast<int64_t>(b0) +
                          static_cast<int64_t>(a1) * static_cast<int64_t>(b1) +
                          static_cast<int64_t>(c));
}

template <class Elem, class Fn>
inline uint32_t map2(uint32_t a, uint32_t b, Fn fn) {
  const Elem a0 = static_cast<Elem>(a & 0xFFFFu), a1 = static_cast<Elem>(a >> 16);
  const Elem b0 = static_cast<Elem>(b & 0xFFFFu), b1 = static_cast<Elem>(b >> 16);
  return static_cast<uint32_t>(static_cast<uint16_t>(fn(a0, b0))) |
         (static_cast<uint32_t>(static_cast<uint16_t>(fn(a1, b1))) << 16);
}

template <class Elem, class Fn>
inline uint32_t map4(uint32_t a, uint32_t b, Fn fn) {
  uint32_t r = 0u;
  for (int i = 0; i < 4; ++i) {
    const Elem ai = static_cast<Elem>((a >> (8 * i)) & 0xFFu);
    const Elem bi = static_cast<Elem>((b >> (8 * i)) & 0xFFu);
    r |= static_cast<uint32_t>(static_cast<uint8_t>(fn(ai, bi))) << (8 * i);
  }
  return r;
}

template <class T>
inline T absdiff_wrap(T a, T b) {
  const int32_t d = static_cast<int32_t>(a) - static_cast<int32_t>(b);
  return static_cast<T>(d < 0 ? -d : d);
}

}  // namespace detail

// Part A: Partial-mask warp collectives, width < 32, 64-bit shuffle, __activemask, __match_*, __fns
inline void shfl_sync_mask_u32(uint32_t active_mask, uint32_t mask, const uint32_t vals[32],
                               const uint32_t src_lanes[32], uint32_t width, uint32_t out[32],
                               bool pred_out[32] = nullptr) {
  detail::shfl_mask_u32_impl<detail::SHFL_IDX>(active_mask, mask, vals, src_lanes, width, out, pred_out);
}

inline void shfl_up_mask_u32(uint32_t active_mask, uint32_t mask, const uint32_t vals[32],
                             uint32_t delta, uint32_t width, uint32_t out[32],
                             bool pred_out[32] = nullptr) {
  uint32_t p[32];
  detail::fill_uniform_params(delta, p);
  detail::shfl_mask_u32_impl<detail::SHFL_UP>(active_mask, mask, vals, p, width, out, pred_out);
}

inline void shfl_down_mask_u32(uint32_t active_mask, uint32_t mask, const uint32_t vals[32],
                               uint32_t delta, uint32_t width, uint32_t out[32],
                               bool pred_out[32] = nullptr) {
  uint32_t p[32];
  detail::fill_uniform_params(delta, p);
  detail::shfl_mask_u32_impl<detail::SHFL_DOWN>(active_mask, mask, vals, p, width, out, pred_out);
}

inline void shfl_xor_mask_u32(uint32_t active_mask, uint32_t mask, const uint32_t vals[32],
                              uint32_t lane_mask, uint32_t width, uint32_t out[32],
                              bool pred_out[32] = nullptr) {
  uint32_t p[32];
  detail::fill_uniform_params(lane_mask, p);
  detail::shfl_mask_u32_impl<detail::SHFL_XOR>(active_mask, mask, vals, p, width, out, pred_out);
}

inline void shfl_sync_mask_u64(uint32_t active_mask, uint32_t mask, const uint64_t vals[32],
                                const uint32_t src_lanes[32], uint32_t width, uint64_t out[32]) {
  detail::shfl_mask_u64_impl<detail::SHFL_IDX>(active_mask, mask, vals, src_lanes, width, out);
}

inline void shfl_up_mask_u64(uint32_t active_mask, uint32_t mask, const uint64_t vals[32],
                              uint32_t delta, uint32_t width, uint64_t out[32]) {
  uint32_t p[32];
  detail::fill_uniform_params(delta, p);
  detail::shfl_mask_u64_impl<detail::SHFL_UP>(active_mask, mask, vals, p, width, out);
}

inline void shfl_down_mask_u64(uint32_t active_mask, uint32_t mask, const uint64_t vals[32],
                                uint32_t delta, uint32_t width, uint64_t out[32]) {
  uint32_t p[32];
  detail::fill_uniform_params(delta, p);
  detail::shfl_mask_u64_impl<detail::SHFL_DOWN>(active_mask, mask, vals, p, width, out);
}

inline void shfl_xor_mask_u64(uint32_t active_mask, uint32_t mask, const uint64_t vals[32],
                               uint32_t lane_mask, uint32_t width, uint64_t out[32]) {
  uint32_t p[32];
  detail::fill_uniform_params(lane_mask, p);
  detail::shfl_mask_u64_impl<detail::SHFL_XOR>(active_mask, mask, vals, p, width, out);
}

inline uint64_t shfl_sync_u64_full(uint32_t mask, uint64_t v, uint32_t src_lane, uint32_t width = 32u) {
  return detail::shfl_u64_full_impl<detail::SHFL_IDX>(mask, v, src_lane, width);
}

inline uint64_t shfl_up_u64_full(uint32_t mask, uint64_t v, uint32_t delta, uint32_t width = 32u) {
  return detail::shfl_u64_full_impl<detail::SHFL_UP>(mask, v, delta, width);
}

inline uint64_t shfl_down_u64_full(uint32_t mask, uint64_t v, uint32_t delta, uint32_t width = 32u) {
  return detail::shfl_u64_full_impl<detail::SHFL_DOWN>(mask, v, delta, width);
}

inline uint64_t shfl_xor_u64_full(uint32_t mask, uint64_t v, uint32_t lane_mask, uint32_t width = 32u) {
  return detail::shfl_u64_full_impl<detail::SHFL_XOR>(mask, v, lane_mask, width);
}

inline uint32_t ballot_sync_mask(uint32_t active_mask, uint32_t mask, const bool preds[32]) {
  detail::check_warp_mask(active_mask, mask);
  uint32_t r = 0u;
  for (uint32_t i = 0u; i < 32u; ++i)
    if (((mask >> i) & 1u) != 0u && preds[i]) r |= (1u << i);
  return r;
}

inline uint32_t activemask_of(uint32_t active_mask) { return active_mask; }

inline void match_any_sync_u32(uint32_t active_mask, uint32_t mask, const uint32_t vals[32], uint32_t out[32]) {
  detail::check_warp_mask(active_mask, mask);
  for (uint32_t i = 0u; i < 32u; ++i) {
    if (((mask >> i) & 1u) == 0u) { out[i] = 0u; continue; }
    uint32_t m = 0u;
    for (uint32_t j = 0u; j < 32u; ++j)
      if (((mask >> j) & 1u) != 0u && vals[j] == vals[i]) m |= (1u << j);
    out[i] = m;
  }
}

inline void match_any_sync_u64(uint32_t active_mask, uint32_t mask, const uint64_t vals[32], uint32_t out[32]) {
  detail::check_warp_mask(active_mask, mask);
  for (uint32_t i = 0u; i < 32u; ++i) {
    if (((mask >> i) & 1u) == 0u) { out[i] = 0u; continue; }
    uint32_t m = 0u;
    for (uint32_t j = 0u; j < 32u; ++j)
      if (((mask >> j) & 1u) != 0u && vals[j] == vals[i]) m |= (1u << j);
    out[i] = m;
  }
}

inline uint32_t match_all_sync_u32(uint32_t active_mask, uint32_t mask, const uint32_t vals[32], int* pred) {
  detail::check_warp_mask(active_mask, mask);
  bool have = false;
  uint32_t ref = 0u;
  for (uint32_t i = 0u; i < 32u; ++i) {
    if (((mask >> i) & 1u) == 0u) continue;
    if (!have) { ref = vals[i]; have = true; }
    else if (vals[i] != ref) { if (pred) *pred = 0; return 0u; }
  }
  if (pred) *pred = have ? 1 : 0;
  return have ? mask : 0u;
}

inline uint32_t match_all_sync_u64(uint32_t active_mask, uint32_t mask, const uint64_t vals[32], int* pred) {
  detail::check_warp_mask(active_mask, mask);
  bool have = false;
  uint64_t ref = 0ull;
  for (uint32_t i = 0u; i < 32u; ++i) {
    if (((mask >> i) & 1u) == 0u) continue;
    if (!have) { ref = vals[i]; have = true; }
    else if (vals[i] != ref) { if (pred) *pred = 0; return 0u; }
  }
  if (pred) *pred = have ? 1 : 0;
  return have ? mask : 0u;
}

inline uint32_t fns(uint32_t mask, uint32_t base, int offset) {
  if (base >= 32u || mask == 0u) return 0xFFFFFFFFu;
  if (offset == 0) return ((mask >> base) & 1u) ? base : 0xFFFFFFFFu;
  if (offset > 0) {
    int seen = 0;
    for (uint32_t i = base; i < 32u; ++i)
      if (((mask >> i) & 1u) != 0u && ++seen == offset) return i;
    return 0xFFFFFFFFu;
  }
  int seen = 0;
  const int target = -offset;
  for (int i = static_cast<int>(base); i >= 0; --i)
    if (((mask >> i) & 1u) != 0u && ++seen == target) return static_cast<uint32_t>(i);
  return 0xFFFFFFFFu;
}

// Part B: movmatrix.sync.aligned.m8n8.trans.b16 (real fiber warp instruction)
inline uint32_t movmatrix_m8n8_trans_b16(uint32_t src) {
  if (!B.cur || B.cur->state != RUN) stop("movmatrix outside a running warp");
  return warp_op(detail::movmatrix_b16_warp, &src, 1u).out[0];
}

// Part C: cp.async src-size < bytes (.ca 4/8/16, .cg 16), wait_all, Ampere mbarrier
inline void copy_async_srcsize(void* dst, const void* src, uint32_t bytes, uint32_t src_size, CachePolicy policy = CA) {
  if (!B.cur || B.cur->state != RUN) stop("cp.async outside a running fiber");
  if (policy == CG && bytes != 16u) stop("cp.async.cg requires 16 bytes");
  if (policy == CA && bytes != 4u && bytes != 8u && bytes != 16u) stop("cp.async.ca requires 4, 8, or 16 bytes");
  if (src_size > bytes) stop("cp.async src-size exceeds bytes");
  check_shared(dst, bytes, bytes, "cp.async: the destination is outside shared memory or not aligned");
  if (src_size > 0u && ((uintptr_t)src & (bytes - 1u)) != 0u) stop("cp.async: the source is not aligned");
  if (races_store) races_store(dst, bytes);
  memset(dst, 0xA5, bytes);
  detail::state().copies.push_back({dst, src, bytes, src_size, B.cur, nullptr, 0ull});
}

inline void copies_wait_all_srcsize() {
  if (!B.cur || B.cur->state != RUN) stop("cp.async.wait_all outside a running fiber");
  auto& copies = detail::state().copies;
  size_t keep = 0u;
  for (const detail::PendingCopy& c : copies) {
    if (c.owner == B.cur && !c.bound_bar) detail::materialize_copy(c);
    else copies[keep++] = c;
  }
  copies.resize(keep);
}

inline void mbar_init(uint64_t* bar, uint32_t count) {
  check_shared(bar, 8u, 8u, "mbarrier outside shared memory or misaligned");
  if (count == 0u || count >= (1u << 20)) stop("mbarrier count out of range");
  if (detail::find_mbar(bar)) stop("mbarrier already initialized");
  detail::MBarSlot slot{bar, count, count, 0u, 0ull};
  detail::state().mbars.push_back(slot);
  detail::mbar_write(slot);
}

inline uint64_t mbar_arrive_impl(uint64_t* bar, bool drop) {
  check_shared(bar, 8u, 8u, "mbarrier outside shared memory or misaligned");
  detail::MBarSlot* s = detail::find_mbar(bar);
  if (!s) stop("mbarrier not initialized");
  const uint64_t cur_phase = s->phase;
  const uint64_t tok = static_cast<uint64_t>(detail::mbar_state_word(*s)) << 32;
  if (drop && s->next_expected > 0u) --s->next_expected;
  if (++s->arrived >= s->expected) {
    auto& copies = detail::state().copies;
    size_t keep = 0u;
    for (const detail::PendingCopy& c : copies) {
      if (c.bound_bar == bar && c.bound_phase == cur_phase) detail::materialize_copy(c);
      else copies[keep++] = c;
    }
    copies.resize(keep);
    s->arrived = 0u;
    s->expected = s->next_expected;
    ++s->phase;
  }
  detail::mbar_write(*s);
  return tok;
}

inline uint64_t mbar_arrive(uint64_t* bar) { return mbar_arrive_impl(bar, false); }
inline uint64_t mbar_arrive_drop(uint64_t* bar) { return mbar_arrive_impl(bar, true); }

inline uint64_t mbar_arrive_nocomp(uint64_t* bar, uint32_t count = 1u) {
  // Captured on sm_89: mbarrier.arrive.noComplete.shared.b64 lowers to MEMBAR.ALL.CTA + ATOMS.ADD [bar+4].
  check_shared(bar, 8u, 8u, "mbarrier outside shared memory or misaligned");
  detail::MBarSlot* s = detail::find_mbar(bar);
  if (!s) stop("mbarrier not initialized");
  if (count == 0u || count >= (1u << 20)) stop("mbarrier count out of range");
  if (static_cast<uint64_t>(s->arrived) + count >= s->expected)
    stop("mbarrier.arrive.noComplete would complete phase");
  const uint64_t tok = static_cast<uint64_t>(detail::mbar_state_word(*s)) << 32;
  s->arrived += count;
  detail::mbar_write(*s);
  return tok;
}

inline uint32_t mbar_pending_count(uint64_t tok) {
  // Matches sm_89 PTX mbarrier.pending_count.b64 SASS: LOP3 0x7fffffff + IADD3 -R0, -0x80000000.
  return 0x80000000u - (static_cast<uint32_t>(tok >> 32) & 0x7FFFFFFFu);
}

inline void mbar_cp_async_arrive(uint64_t* bar) {
  check_shared(bar, 8u, 8u, "mbarrier outside shared memory or misaligned");
  detail::MBarSlot* s = detail::find_mbar(bar);
  if (!s) stop("mbarrier not initialized");
  for (detail::PendingCopy& c : detail::state().copies) {
    if (c.owner == B.cur && !c.bound_bar) {
      c.bound_bar = bar;
      c.bound_phase = s->phase;
    }
  }
}

inline bool mbar_test_wait_parity(const uint64_t* bar, uint32_t parity) {
  check_shared(bar, 8u, 8u, "mbarrier outside shared memory or misaligned");
  detail::MBarSlot* s = detail::find_mbar(bar);
  if (!s) stop("mbarrier not initialized");
  return (s->phase & 1ull) != (parity & 1u);
}

inline bool mbar_test_wait(const uint64_t* bar, uint64_t tok) {
  return mbar_test_wait_parity(bar, static_cast<uint32_t>(tok >> 63));
}

inline void mbar_inval(uint64_t* bar) {
  check_shared(bar, 8u, 8u, "mbarrier outside shared memory or misaligned");
  auto& mbars = detail::state().mbars;
  for (const detail::PendingCopy& c : detail::state().copies)
    if (c.bound_bar == bar) stop("mbarrier invalidated with pending cp.async");
  for (size_t i = 0u; i < mbars.size(); ++i) {
    if (mbars[i].addr == bar) {
      mbars.erase(mbars.begin() + static_cast<ptrdiff_t>(i));
      *bar = 0ull;
      return;
    }
  }
  stop("mbarrier not initialized");
}

// Part D: u32/i32/u64/i64 atomics, float (global FTZ vs shared non-FTZ), half2/bf162, scopes
#define OPS_ADA_L3_ATOMIC_CAS_LOOP(TYPE, NAME, EXPR)                                              \
  inline TYPE NAME(TYPE* p, TYPE v, MemScope scope = GPU) {                                       \
    (void)detail::check_atomic(p, scope, #NAME " invalid address or fiber");                      \
    const int mo = detail::mem_order(scope), lo = detail::load_order(scope);                      \
    TYPE old = __atomic_load_n(p, lo);                                                            \
    for (;;) {                                                                                    \
      const TYPE next = (EXPR);                                                                   \
      if (__atomic_compare_exchange_n(p, &old, next, false, mo, lo)) return old;                  \
    }                                                                                             \
  }

inline uint32_t atomic_sub_u32(uint32_t* p, uint32_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_sub_u32 invalid address or fiber");
  return __atomic_fetch_sub(p, v, detail::mem_order(scope));
}
inline int32_t atomic_sub_i32(int32_t* p, int32_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_sub_i32 invalid address or fiber");
  return static_cast<int32_t>(__atomic_fetch_sub(reinterpret_cast<uint32_t*>(p), static_cast<uint32_t>(v), detail::mem_order(scope)));
}
inline int32_t atomic_add_i32(int32_t* p, int32_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_add_i32 invalid address or fiber");
  return static_cast<int32_t>(__atomic_fetch_add(reinterpret_cast<uint32_t*>(p), static_cast<uint32_t>(v), detail::mem_order(scope)));
}
inline uint32_t atomic_xor_u32(uint32_t* p, uint32_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_xor_u32 invalid address or fiber");
  return __atomic_fetch_xor(p, v, detail::mem_order(scope));
}
inline uint32_t atomic_exch_u32(uint32_t* p, uint32_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_exch_u32 invalid address or fiber");
  return __atomic_exchange_n(p, v, detail::mem_order(scope));
}
inline uint32_t atomic_cas_u32(uint32_t* p, uint32_t cmp, uint32_t val, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_cas_u32 invalid address or fiber");
  const int mo = detail::mem_order(scope), lo = detail::load_order(scope);
  uint32_t expected = cmp;
  (void)__atomic_compare_exchange_n(p, &expected, val, false, mo, lo);
  return expected;
}
OPS_ADA_L3_ATOMIC_CAS_LOOP(uint32_t, atomic_min_u32, v < old ? v : old)
OPS_ADA_L3_ATOMIC_CAS_LOOP(int32_t, atomic_min_i32, v < old ? v : old)
OPS_ADA_L3_ATOMIC_CAS_LOOP(int32_t, atomic_max_i32, v > old ? v : old)

inline uint64_t atomic_add_u64(uint64_t* p, uint64_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_add_u64 invalid address or fiber");
  return __atomic_fetch_add(p, v, detail::mem_order(scope));
}
inline uint64_t atomic_and_u64(uint64_t* p, uint64_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_and_u64 invalid address or fiber");
  return __atomic_fetch_and(p, v, detail::mem_order(scope));
}
inline uint64_t atomic_or_u64(uint64_t* p, uint64_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_or_u64 invalid address or fiber");
  return __atomic_fetch_or(p, v, detail::mem_order(scope));
}
inline uint64_t atomic_xor_u64(uint64_t* p, uint64_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_xor_u64 invalid address or fiber");
  return __atomic_fetch_xor(p, v, detail::mem_order(scope));
}
inline uint64_t atomic_exch_u64(uint64_t* p, uint64_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_exch_u64 invalid address or fiber");
  return __atomic_exchange_n(p, v, detail::mem_order(scope));
}
inline uint64_t atomic_cas_u64(uint64_t* p, uint64_t cmp, uint64_t val, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_cas_u64 invalid address or fiber");
  const int mo = detail::mem_order(scope), lo = detail::load_order(scope);
  uint64_t expected = cmp;
  (void)__atomic_compare_exchange_n(p, &expected, val, false, mo, lo);
  return expected;
}
OPS_ADA_L3_ATOMIC_CAS_LOOP(uint64_t, atomic_min_u64, v < old ? v : old)
OPS_ADA_L3_ATOMIC_CAS_LOOP(uint64_t, atomic_max_u64, v > old ? v : old)
OPS_ADA_L3_ATOMIC_CAS_LOOP(int64_t, atomic_min_i64, v < old ? v : old)
OPS_ADA_L3_ATOMIC_CAS_LOOP(int64_t, atomic_max_i64, v > old ? v : old)
#undef OPS_ADA_L3_ATOMIC_CAS_LOOP

inline float atomic_add_f32(float* p, float v, MemScope scope = GPU) {
  // Captured on sm_89: global emits ATOMG.E.ADD.F32.FTZ.RN.STRONG.*; shared emits ATOMS.CAST.SPIN (non-FTZ).
  const bool is_shared = detail::check_atomic(p, scope, "atomic_add_f32 invalid address or fiber");
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
  const int mo = detail::mem_order(scope), lo = detail::load_order(scope);
  uint32_t old = __atomic_load_n(u, lo);
  const uint32_t vb = bits<uint32_t>(v);
  for (;;) {
    const uint32_t a = is_shared ? old : ops_ada::detail::ftz_f32(old);
    const uint32_t b = is_shared ? vb : ops_ada::detail::ftz_f32(vb);
    uint32_t next = ops_ada::detail::f32_add_core(a, b, ops_ada::RN);
    if (!is_shared) next = ops_ada::detail::ftz_f32(next);
    if (__atomic_compare_exchange_n(u, &old, next, false, mo, lo)) return bits<float>(old);
  }
}

inline uint32_t atomic_add_half2(uint32_t* p, uint32_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_add_half2 invalid address or fiber");
  const int mo = detail::mem_order(scope), lo = detail::load_order(scope);
  uint32_t old = __atomic_load_n(p, lo);
  for (;;) {
    const uint32_t next = ops_ada::hadd2(old, v);
    if (__atomic_compare_exchange_n(p, &old, next, false, mo, lo)) return old;
  }
}

inline uint32_t atomic_add_bf162(uint32_t* p, uint32_t v, MemScope scope = GPU) {
  (void)detail::check_atomic(p, scope, "atomic_add_bf162 invalid address or fiber");
  const int mo = detail::mem_order(scope), lo = detail::load_order(scope);
  uint32_t old = __atomic_load_n(p, lo);
  for (;;) {
    const uint32_t next = ops_ada::bf162_add(old, v);
    if (__atomic_compare_exchange_n(p, &old, next, false, mo, lo)) return old;
  }
}

// Part E: dp2a.{lo,hi}, vabsdiff/vmax/vmin/vset SIMD, named barriers (id 0..15)
inline int32_t dp2a_lo_s32_s32(uint32_t a, uint32_t b, int32_t c) { return detail::dp2a_eval<int32_t, int16_t, int8_t>(a, b, c, false); }
inline int32_t dp2a_hi_s32_s32(uint32_t a, uint32_t b, int32_t c) { return detail::dp2a_eval<int32_t, int16_t, int8_t>(a, b, c, true); }
inline uint32_t dp2a_lo_u32_u32(uint32_t a, uint32_t b, uint32_t c) { return detail::dp2a_eval<uint32_t, uint16_t, uint8_t>(a, b, c, false); }
inline uint32_t dp2a_hi_u32_u32(uint32_t a, uint32_t b, uint32_t c) { return detail::dp2a_eval<uint32_t, uint16_t, uint8_t>(a, b, c, true); }
inline int32_t dp2a_lo_s32_u32(uint32_t a, uint32_t b, int32_t c) { return detail::dp2a_eval<int32_t, int16_t, uint8_t>(a, b, c, false); }
inline int32_t dp2a_hi_s32_u32(uint32_t a, uint32_t b, int32_t c) { return detail::dp2a_eval<int32_t, int16_t, uint8_t>(a, b, c, true); }
inline int32_t dp2a_lo_u32_s32(uint32_t a, uint32_t b, int32_t c) { return detail::dp2a_eval<int32_t, uint16_t, int8_t>(a, b, c, false); }
inline int32_t dp2a_hi_u32_s32(uint32_t a, uint32_t b, int32_t c) { return detail::dp2a_eval<int32_t, uint16_t, int8_t>(a, b, c, true); }

inline uint32_t vabsdiffu2(uint32_t a, uint32_t b) { return detail::map2<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return detail::absdiff_wrap(x, y); }); }
inline uint32_t vabsdiffs2(uint32_t a, uint32_t b) { return detail::map2<int16_t>(a, b, [](int16_t x, int16_t y) { return static_cast<uint16_t>(detail::absdiff_wrap(x, y)); }); }
inline uint32_t vabsdiffu4(uint32_t a, uint32_t b) { return detail::map4<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return detail::absdiff_wrap(x, y); }); }
inline uint32_t vabsdiffs4(uint32_t a, uint32_t b) { return detail::map4<int8_t>(a, b, [](int8_t x, int8_t y) { return static_cast<uint8_t>(detail::absdiff_wrap(x, y)); }); }
inline uint32_t vmaxu2(uint32_t a, uint32_t b) { return detail::map2<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return x > y ? x : y; }); }
inline uint32_t vmaxs2(uint32_t a, uint32_t b) { return detail::map2<int16_t>(a, b, [](int16_t x, int16_t y) { return x > y ? x : y; }); }
inline uint32_t vmaxu4(uint32_t a, uint32_t b) { return detail::map4<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return x > y ? x : y; }); }
inline uint32_t vmaxs4(uint32_t a, uint32_t b) { return detail::map4<int8_t>(a, b, [](int8_t x, int8_t y) { return x > y ? x : y; }); }
inline uint32_t vminu2(uint32_t a, uint32_t b) { return detail::map2<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return x < y ? x : y; }); }
inline uint32_t vmins2(uint32_t a, uint32_t b) { return detail::map2<int16_t>(a, b, [](int16_t x, int16_t y) { return x < y ? x : y; }); }
inline uint32_t vminu4(uint32_t a, uint32_t b) { return detail::map4<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return x < y ? x : y; }); }
inline uint32_t vmins4(uint32_t a, uint32_t b) { return detail::map4<int8_t>(a, b, [](int8_t x, int8_t y) { return x < y ? x : y; }); }

#define OPS_ADA_L3_VSET_PAIR(NAME, OP)                                                                                  \
  inline uint32_t vset##NAME##u2(uint32_t a, uint32_t b) { return detail::map2<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return uint16_t((x) OP (y)); }); } \
  inline uint32_t vset##NAME##s2(uint32_t a, uint32_t b) { return detail::map2<int16_t>(a, b, [](int16_t x, int16_t y) { return uint16_t((x) OP (y)); }); } \
  inline uint32_t vset##NAME##u4(uint32_t a, uint32_t b) { return detail::map4<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return uint8_t((x) OP (y)); }); } \
  inline uint32_t vset##NAME##s4(uint32_t a, uint32_t b) { return detail::map4<int8_t>(a, b, [](int8_t x, int8_t y) { return uint8_t((x) OP (y)); }); }
inline uint32_t vseteq2(uint32_t a, uint32_t b) { return detail::map2<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return uint16_t(x == y); }); }
inline uint32_t vsetne2(uint32_t a, uint32_t b) { return detail::map2<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return uint16_t(x != y); }); }
inline uint32_t vseteq4(uint32_t a, uint32_t b) { return detail::map4<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return uint8_t(x == y); }); }
inline uint32_t vsetne4(uint32_t a, uint32_t b) { return detail::map4<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return uint8_t(x != y); }); }
OPS_ADA_L3_VSET_PAIR(lt, <)
OPS_ADA_L3_VSET_PAIR(le, <=)
OPS_ADA_L3_VSET_PAIR(gt, >)
OPS_ADA_L3_VSET_PAIR(ge, >=)
#undef OPS_ADA_L3_VSET_PAIR

class NamedBarrierPool {
 public:
  explicit NamedBarrierPool(uint32_t max_threads = 1024u) : max_threads_(max_threads) {}
  void arrive(uint32_t id, uint32_t cnt) {
    if (id >= 16u) stop("named barrier id out of range");
    if (cnt == 0u || cnt > max_threads_) stop("named barrier count out of range");
    if ((cnt % 32u) != 0u) stop("named barrier count must be multiple of 32");
    Slot& s = slots_[id];
    if (s.arrived > 0u && s.active_cnt != cnt) stop("named barrier count mismatch");
    s.active_cnt = cnt;
    if (++s.arrived == cnt) {
      s.arrived = 0u;
      s.active_cnt = 0u;
      ++s.phase;
    }
  }
  bool try_wait(uint32_t id, uint32_t parity) const {
    if (id >= 16u) stop("named barrier id out of range");
    return (slots_[id].phase & 1u) != (parity & 1u);
  }
  uint32_t phase(uint32_t id) const {
    if (id >= 16u) stop("named barrier id out of range");
    return slots_[id].phase;
  }
 private:
  struct Slot { uint32_t arrived = 0u, active_cnt = 0u, phase = 0u; };
  uint32_t max_threads_;
  Slot slots_[16]{};
};

// Part F: 3D block launch wrapper (zero ABI bump; Fiber::tid and Block::dims are already uint3/dim3)
inline dim3 block_dim_3d() {
  const detail::L3State& s = detail::state();
  return s.in_3d ? s.dim3d : B.dims;
}

inline uint3 thread_idx_3d() {
  if (!B.cur) stop("thread_idx_3d outside a running fiber");
  const detail::L3State& s = detail::state();
  if (!s.in_3d) return B.cur->tid;
  const uint32_t lin = B.cur->tid.x;
  const uint32_t bx = s.dim3d.x, by = s.dim3d.y;
  return {lin % bx, (lin / bx) % by, lin / (bx * by)};
}

inline void run_grid_3d(dim3 grid, dim3 dims, size_t smem, std::function<void()> body) {
  if (dims.x == 0u || dims.y == 0u || dims.z == 0u || dims.x > 1024u || dims.y > 1024u || dims.z > 64u)
    stop("3D block dimensions exceed sm_89 limit");
  const uint64_t total = static_cast<uint64_t>(dims.x) * dims.y * dims.z;
  if (total > 1024ull) stop("3D block dimensions exceed sm_89 limit");
  if ((total % 32ull) != 0ull) stop("3D block thread count must be multiple of 32");
  detail::L3State& s = detail::state();
  const dim3 prev_dim = s.dim3d;
  const bool prev_in = s.in_3d;
  s.dim3d = dims;
  s.in_3d = true;
  struct Restore {
    detail::L3State& st; dim3 d; bool in;
    ~Restore() { st.dim3d = d; st.in_3d = in; }
  } restore{s, prev_dim, prev_in};
  run_grid(grid, dim3(static_cast<uint32_t>(total), 1u, 1u), smem, std::move(body));
}

}  // namespace ops_ada_l3
}  // namespace emu

#endif
