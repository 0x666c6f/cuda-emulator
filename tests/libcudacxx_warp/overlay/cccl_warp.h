// SPDX-License-Identifier: Apache-2.0
// The warp instructions under cuda/warp of libcu++, over any lanes of a warp: shfl.sync.b32 in its four modes, vote.ballot and match on 32 bits. Outside API 1.
//
// The scheduler has lanes of a mask meet at a match and at a reduction, and all 32 at a shuffle. So a shuffle over some lanes is one match, by which its lanes know that they are at the
// same one, and then an OR for each lane that another one reads. That has the answers of a device and orders no memory, as there; it says nothing about time.
#ifndef CUDA_EMULATOR_CCCL_WARP_H
#define CUDA_EMULATOR_CCCL_WARP_H

#include "cuda_emu.h"

namespace emu {
namespace cccl {

inline uint32_t lane() {
  running_lane();
  return B.cur->tid.x % 32u;
}
inline uint32_t any_bits(uint32_t mask, uint32_t bits) {
  const uint32_t in[2] = {mask, bits};
  return warp_op(reduce_warp<Reduce::or_b32>, in, 2).out[0];
}
/* All lanes of the mask are here with these two words. A lane that is elsewhere, or has ended, stops the launch in the scheduler. */
inline void agree(uint32_t mask, uint32_t what, uint32_t with, const char* unlike) {
  const uint32_t in[3] = {mask, what, with};
  if (!warp_op(match_warp<true, 2>, in, 3).out[0]) stop(unlike);
}

template <bool ALL>
inline uint32_t match(uint32_t mask, uint32_t value) {
  if (!(mask >> lane() & 1u)) stop("the mask of a warp match does not have the calling lane");
  const uint32_t in[2] = {mask, value};
  return warp_op(match_warp<ALL, 1>, in, 2).out[0];
}
inline uint32_t match_any(uint32_t mask, uint32_t value) { return match<false>(mask, value); }
inline uint32_t match_all(uint32_t mask, uint32_t value, int* pred) {
  const uint32_t all = match<true>(mask, value);
  *pred = all != 0;
  return all;
}
inline uint32_t ballot(uint32_t mask, bool vote) {
  const uint32_t mine = lane(), in = vote;
  if (!(mask >> mine & 1u)) stop("the mask of a warp ballot does not have the calling lane");
  if (mask == 0xFFFFFFFFu) return warp_op(ballot_warp, &in, 1).out[0];
  agree(mask, 0x62616C00u, 0, "the lanes in the mask of a warp ballot are at different instructions");
  return any_bits(mask, in << mine);
}

enum class Shuffle : uint32_t { up, down, butterfly, index };
/* `clamp` is c of the instruction: the clamp value in bits 0 to 4 and the mask of the segment in bits 8 to 12. `pred` is its p: whether the source is in the segment, else a lane keeps its own word. */
inline uint32_t shuffle_sync(Shuffle mode, uint32_t mask, uint32_t word, uint32_t offset, uint32_t clamp, bool& pred) {
  const uint32_t mine = lane(), by = offset & 31u, segment = clamp >> 8 & 31u;
  if (!(mask >> mine & 1u)) stop("the mask of a warp shuffle does not have the calling lane");
  const uint32_t first = mine & segment, bound = first | (clamp & 31u & ~segment);
  uint32_t from = 0;
  if (mode == Shuffle::up) {
    pred = mine >= by && mine - by >= bound;
    from = mine - by;
  } else {
    from = mode == Shuffle::down ? mine + by : mode == Shuffle::butterfly ? mine ^ by : first | (by & ~segment);
    pred = from <= bound;
  }
  if (!pred) from = mine;
  if (!(mask >> from & 1u)) stop("a warp shuffle reads a lane outside its mask");
  agree(mask, 0x73680000u | uint32_t(mode) << 5 | (clamp & 0x1F1Fu), mode == Shuffle::index ? 0 : by, "the lanes of a warp shuffle disagree on its mode, width or offset");
  if (mask == 0xFFFFFFFFu) {
    const uint32_t in[2] = {word, from};
    return warp_op(shuffle_index_warp, in, 2).out[0];
  }
  uint32_t got = 0;
  const uint32_t read = any_bits(mask, 1u << from);
  for (uint32_t source = 0; source < 32u; ++source) {
    if (!(read >> source & 1u)) continue;
    const uint32_t sent = any_bits(mask, source == mine ? word : 0u);
    if (source == from) got = sent;
  }
  return got;
}

/* lane_mask::all_active() has one place in the source for all its callers, and by that place the emulator tells which lanes are together. */
__attribute__((error("lane_mask::all_active() of cuda/warp is not supported by the emulator: use lane_mask{__activemask()}"))) uint32_t active_lanes();

}  // namespace cccl
}  // namespace emu

#endif
