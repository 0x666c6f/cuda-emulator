// SPDX-License-Identifier: Apache-2.0
// What tools/inline_ptx.py calls for bulk copies, bulk reductions and the transactions of an mbarrier. Not for use by hand. docs/PTX_BULK.md has the rules.
#ifndef CUDA_EMU_PTX_BULK_H
#define CUDA_EMU_PTX_BULK_H

#include "bulk.h"
#include "ptx_inline.h"

namespace emu::ptx::bulk {
namespace engine = ::emu::bulk;

/* ---- addresses: shared::cta and shared::cluster have 32 bits, or 64 as a generic address ---- */

enum class Space { cta, cluster };
template <Space S>
inline uint8_t* place(uint32_t address, size_t bytes) {
  return engine::window(address, bytes, S == Space::cta, S == Space::cta ? "bulk or mbarrier: an address outside the block's shared memory" : "bulk or mbarrier: an address outside the shared memory of the cluster");
}
template <Space>
inline uint8_t* place(uint64_t address, size_t) { return reinterpret_cast<uint8_t*>(uintptr_t(address)); }
template <Space S, class A>
inline uint64_t* barrier(A address) { return reinterpret_cast<uint64_t*>(place<S>(address, 8)); }

inline void multiple_of_16(uint32_t bytes) {
  if (bytes % 16u) stop("a bulk copy of bytes that are no multiple of 16: a GB10 leaves out the rest");
}
inline const uint8_t* global(uint64_t address, uint32_t bytes, bool write) {
  running_lane();
  if (!address || address % 16u) stop("a bulk copy: a global address that is null or not a multiple of 16");
  if (!Region::can_access(address, bytes, write)) stop("a bulk copy: address binding");
  if (touches(address, bytes, B.sm, B.sm_cap)) stop("a bulk copy: a shared address in place of a global one");
  if (write && touches(address, bytes, B.weights, B.weight_bytes)) stop("a bulk copy into read-only weights");
  return reinterpret_cast<const uint8_t*>(uintptr_t(address));
}
inline uint8_t* aligned(uint8_t* p) {
  if (uintptr_t(p) % 16u) stop("a bulk copy: a shared address that is not a multiple of 16");
  return p;
}

/* st.bulk: zeros. Shared memory by 32 bits, or by a generic address. */
template <class A, class N>
inline void zero(A address, N bytes) {
  running_lane();
  if (bytes % 8u || bytes > 16777216u) stop("st.bulk of a size that is no multiple of 8 or above 16777216: a GB10 leaves out the rest");
  if (!bytes) return;
  uint8_t* const p = place<Space::cta>(address, size_t(bytes));
  check_shared(p, size_t(bytes), 8, "st.bulk at an address that is not a multiple of 8, or outside the launch's shared memory");
  for (size_t i = 0; i < size_t(bytes); i += 8) *reinterpret_cast<volatile uint64_t*>(p + i) = 0;
}
/* The 128 bytes of discard.L2 and applypriority.L2::evict_normal. After a discard they have no value that anyone may use: 0xA5 is here. */
inline void line_of_l2(uint64_t address, bool discard) {
  running_lane();
  if (!address || address % 128u) stop("discard or applypriority: an address that is null or not a multiple of 128");
  if (touches(address, 128, B.sm, B.sm_cap) || !Region::can_access(address, 128, discard)) stop("discard or applypriority: address binding");
  if (discard)
    for (uint32_t i = 0; i < 128; i += 8) *reinterpret_cast<volatile uint64_t*>(uintptr_t(address + i)) = 0xA5A5A5A5A5A5A5A5u;
}

/* ---- mbarrier ---- */

template <Space S, class A>
inline uint64_t arrive(A word, uint32_t count, uint32_t expect, bool drop) { return engine::arrive(barrier<S>(word), count, expect, drop); }
/* .noComplete: the phase goes on, so more arrivals must be missing. The state has their number. */
template <Space S, class A>
inline uint64_t arrive_part(A word, uint32_t count, bool drop) {
  const uint64_t state = engine::arrive(barrier<S>(word), count, 0, drop);
  if (!count || count >= mbarrier_pending(state)) stop("an mbarrier.arrive.noComplete that ends the phase, or of no arrival");
  return state;
}
/* Bit 0 of the word is set in layout v1. */
template <class A>
inline bool layout(A word, uint32_t version) { return (*barrier<Space::cta>(word) & 1u) == version; }
template <Space S, class A>
inline void transact(A word, uint32_t bytes, bool more) { engine::transact(barrier<S>(word), bytes, more); }
template <class A>
inline void init(A word, uint32_t count, uint32_t version = 0) { mbarrier_init(barrier<Space::cta>(word), count, version); }
template <class A>
inline void inval(A word) { mbarrier_inval(barrier<Space::cta>(word)); }
/* The parity of a phase, or a state, of which bit 63 is the parity. */
template <class A>
inline bool wait(A word, uint32_t parity, bool sleep) { return mbarrier_wait(barrier<Space::cta>(word), parity & 1u, sleep); }
template <class A>
inline bool wait_state(A word, uint64_t state, bool sleep) { return mbarrier_wait(barrier<Space::cta>(word), state >> 63, sleep); }

/* ---- copies ---- */

/* From global memory. The first `skip` and the last `tail` bytes, up to 15 each, may be outside of the source's object: they are not read here, and what is in their place is 0xA5. */
template <Space S, class D, class W>
inline void copy(D to, uint64_t from, uint32_t bytes, W word, uint32_t skip = 0, uint32_t tail = 0) {
  multiple_of_16(bytes);
  if (skip > 15u || tail > 15u) stop("cp.async.bulk.ignore_oob ignores up to 15 bytes at each end");
  if (!bytes) return;
  if (skip + tail >= bytes) stop("cp.async.bulk.ignore_oob that ignores all bytes");
  const uint8_t* const source = global(from, 1, false);
  if (!Region::can_access(from + skip, bytes - skip - tail, false)) stop("a bulk copy: address binding");
  if (touches(from, bytes, B.sm, B.sm_cap)) stop("a bulk copy: a shared address in place of a global one");
  uint8_t* const target = aligned(place<S>(to, bytes));
  engine::start({barrier<S>(word), target, source, bytes, 16, true, [=](uint32_t a, uint32_t z) {
                   const uint32_t first = a > skip ? a : skip, last = z < bytes - tail ? z : bytes - tail;
                   if (first < last) memcpy(target + first, source + first, last - first);
                 }});
}
/* To the blocks of the mask, at the place that `to` and `word` have in theirs. */
template <Space S, class D, class W>
inline void multicast(D to, uint64_t from, uint32_t bytes, W word, uint32_t mask) {
  multiple_of_16(bytes);
  if (!bytes) return;
  const uint8_t* const source = global(from, bytes, false);
  uint8_t* const target = aligned(place<S>(to, bytes));
  uint64_t* const barrier_ = barrier<S>(word);
  for (uint32_t rank = 0; rank < 16; ++rank) {
    if (!(mask >> rank & 1u)) continue;
    uint8_t* const there = engine::at_rank(target, rank);
    engine::start({reinterpret_cast<uint64_t*>(engine::at_rank(reinterpret_cast<uint8_t*>(barrier_), rank)), there, source, bytes, 16, true,
                   [=](uint32_t a, uint32_t z) { memcpy(there + a, source + a, z - a); }});
  }
}
/* From this block to one of the cluster. */
template <class D, class W>
inline void copy_shared(D to, uint32_t from, uint32_t bytes, W word) {
  multiple_of_16(bytes);
  if (!bytes) return;
  const uint8_t* const source = aligned(place<Space::cta>(from, bytes));
  uint8_t* const target = aligned(place<Space::cluster>(to, bytes));
  engine::start({barrier<Space::cluster>(word), target, source, bytes, 16, true, [=](uint32_t a, uint32_t z) { memcpy(target + a, source + a, z - a); }});
}
/* To global memory. Bit i of the mask is for the bytes i, i + 16, … */
inline void copy_out(uint64_t to, uint32_t from, uint32_t bytes, uint32_t mask = 0xFFFF) {
  multiple_of_16(bytes);
  if (!bytes) return;
  uint8_t* const target = const_cast<uint8_t*>(global(to, bytes, true));
  engine::start_out(aligned(place<Space::cta>(from, bytes)), bytes, [=](const uint8_t* data) {
    for (uint32_t i = 0; i < bytes; ++i)
      if (mask >> (i % 16u) & 1u) target[i] = data[i];
  });
}

/* ---- reductions: what is there and the value that comes, element by element ---- */

enum class Op { add, min, max, inc, dec, and_, or_, xor_ };
template <class T>
struct Whole {
  using Bits = std::make_unsigned_t<T>;
  template <Op O>
  static Bits of(Bits was, Bits value) {
    if constexpr (O == Op::add) return Bits(was + value);
    if constexpr (O == Op::min) return T(value) < T(was) ? value : was;
    if constexpr (O == Op::max) return T(value) > T(was) ? value : was;
    if constexpr (O == Op::inc) return was >= value ? 0 : was + 1;
    if constexpr (O == Op::dec) return !was || was > value ? value : was - 1;
    if constexpr (O == Op::and_) return was & value;
    if constexpr (O == Op::or_) return was | value;
    if constexpr (O == Op::xor_) return was ^ value;
  }
};
/* Sums round to nearest even and keep subnormal numbers, also without .noftz. A NaN comes out as 7fffffff or 7fff, but for FP64 as the NaN that comes, else as the one that is
 * there, with all its bits. min and max take the number if one of the two is a NaN, and −0 is less than +0. */
template <class B_, AddKind Kind, int Mantissa>
struct Real {
  using Bits = B_;
  static constexpr Bits kSign = Bits(Bits(1) << (sizeof(Bits) * 8 - 1)), kInfinity = Bits(((Bits(1) << (sizeof(Bits) * 8 - 1 - Mantissa)) - 1) << Mantissa);
  static bool nan(Bits v) { return Bits(v & ~kSign) > kInfinity; }
  template <Op O>
  static Bits of(Bits was, Bits value) {
    if constexpr (O == Op::add && sizeof(Bits) == 8) {
      if (nan(value)) return value;
      if (nan(was)) return was;
      const Bits sum = bits<Bits>(rounding::add<rounding::F64, rounding::rn>(bits<double>(was), bits<double>(value)));
      return nan(sum) ? kSign | kInfinity | (Bits(1) << (Mantissa - 1)) : sum;
    } else if constexpr (O == Op::add) {
      return Bits(atomic_sum<Kind>(was, value, false));
    } else {
      static_assert(O == Op::min || O == Op::max);
      if (nan(was)) return nan(value) ? Bits(~kSign) : value;
      if (nan(value)) return was;
      const auto order = [](Bits v) { return Bits(v & kSign ? ~v : v | kSign); };
      return (order(value) < order(was)) == (O == Op::min) ? value : was;
    }
  }
};
using F16 = Real<uint16_t, AddKind::f16, 10>;
using BF16 = Real<uint16_t, AddKind::bf16, 7>;
using F32 = Real<uint32_t, AddKind::f32, 23>;
using F64 = Real<uint64_t, AddKind::f32, 52>;

template <class T, Op O>
inline void reduce(uint8_t* to, const uint8_t* from, uint32_t bytes) {
  typename T::Bits was, value;
  for (uint32_t i = 0; i < bytes; i += sizeof was) {
    memcpy(&was, to + i, sizeof was);
    memcpy(&value, from + i, sizeof was);
    was = T::template of<O>(was, value);
    memcpy(to + i, &was, sizeof was);
  }
}
template <class T, Op O>
inline void reduce_out(uint64_t to, uint32_t from, uint32_t bytes) {
  multiple_of_16(bytes);
  if (!bytes) return;
  uint8_t* const target = const_cast<uint8_t*>(global(to, bytes, true));
  engine::start_out(aligned(place<Space::cta>(from, bytes)), bytes, [=](const uint8_t* data) { reduce<T, O>(target, data, bytes); });
}
template <class T, Op O, class D, class W>
inline void reduce_shared(D to, uint32_t from, uint32_t bytes, W word) {
  multiple_of_16(bytes);
  if (!bytes) return;
  const uint8_t* const source = aligned(place<Space::cta>(from, bytes));
  uint8_t* const target = aligned(place<Space::cluster>(to, bytes));
  engine::start({barrier<Space::cluster>(word), target, source, bytes, 16, false, [=](uint32_t a, uint32_t z) { reduce<T, O>(target + a, source + a, z - a); }});
}

/* ---- st.async and red.async: what a lane has in registers ---- */

template <unsigned Bytes, class D>
inline uint8_t* whole(D to) {
  uint8_t* const target = place<Space::cluster>(to, Bytes);
  if (uintptr_t(target) % Bytes) stop("st.async or red.async: an address that is not a multiple of the size");
  return target;
}
template <class D, class W, class Reg, size_t N>
inline void store(D to, const Reg (&value)[N], W word) {
  constexpr uint32_t bytes = sizeof value;
  uint8_t* const target = whole<bytes>(to);
  Vector<Reg, N> held;
  memcpy(held.v, value, bytes);
  engine::start({barrier<Space::cluster>(word), target, nullptr, bytes, bytes, true, [=](uint32_t, uint32_t) { memcpy(target, held.v, bytes); }});
}
template <class T, Op O, class D, class W>
inline void reduce_one(D to, typename T::Bits value, W word) {
  constexpr uint32_t bytes = sizeof value;
  uint8_t* const target = whole<bytes>(to);
  engine::start({barrier<Space::cluster>(word), target, nullptr, bytes, bytes, false, [=](uint32_t, uint32_t) { reduce<T, O>(target, reinterpret_cast<const uint8_t*>(&value), bytes); }});
}

inline void prefetch(uint64_t address, uint32_t) {
  running_lane();
  if (!address) stop("cp.async.bulk.prefetch of a null address");
}
/* ---- clusterlaunchcontrol. The answer as a GB10 has it: x in 32 bits, y and z in 16 each, and bit 64 is set if a cluster was canceled ---- */

inline bool canceled(Register128 answer) { return uint64_t(answer >> 64) & 1u; }
inline uint3 first_block(Register128 answer) {
  const uint64_t v = uint64_t(answer);
  return {uint32_t(v), uint32_t(v >> 32) & 0xFFFFu, uint32_t(v >> 48)};
}
inline void try_cancel(uint32_t to, uint32_t word, bool all) {
  running_lane();
  uint8_t* const target = aligned(place<Space::cta>(to, 16));
  uint64_t* const mine = barrier<Space::cta>(word);
  uint3 first = {};
  const bool yes = engine::cancel_cluster(first);
  const uint64_t answer[2] = {yes ? first.x | uint64_t(first.y) << 32 | uint64_t(first.z) << 48 : 0, yes};
  static const uint64_t nowhere[2] = {};
  const engine::Place here = engine::here();
  for (uint32_t rank = all ? 0 : here.rank; rank < (all ? here.size : here.rank + 1); ++rank) {
    uint8_t* const there = all ? engine::at_rank(target, rank) : target;
    engine::start({all ? reinterpret_cast<uint64_t*>(engine::at_rank(reinterpret_cast<uint8_t*>(mine), rank)) : mine, there, nowhere, 16, 16, true,
                   [there, a = answer[0], b = answer[1]](uint32_t, uint32_t) { memcpy(there, &a, 8), memcpy(there + 8, &b, 8); }});
  }
}

/* The emulator has one path to memory, so an order between two of them asks for nothing. A missing fence.proxy is not found. */
inline void proxy_fence() {
  running_lane();
  clobber();
}

}  // namespace emu::ptx::bulk

#endif
