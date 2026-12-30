// SPDX-License-Identifier: Apache-2.0
// One vote or match over a part of a warp, by the cases of check.py. nvcc compiles this for a GPU, and the host compiler for the emulator or for reference.h.
#pragma once
#include <stdint.h>

/* One call of each lane. mask 0: this lane does not call. Bit i of `ended`: lane i has ended before it. */
struct Case {
  uint32_t mask[32];
  int32_t predicate[32];
  uint64_t value[32];
  uint32_t ended, spare;
};
constexpr uint32_t kRounds = 4, kUnset = 0xDEADBEEFu;  // a block has one warp, and four cases in turn
enum Op { ALL, ANY, UNI, BALLOT, ANY_U32, ANY_U64, ANY_F32, ANY_F64, ALL_U32, ALL_U64, ALL_F32, ALL_F64, OPS };

template <class To, class From>
__device__ inline To as(From v) {
  union { From from; To to; } u;
  u.from = v;
  return u.to;
}
/* Two words for each lane: the answer, and the predicate of a match of all. */
__global__ void partial(const Case* cases, uint32_t* out, uint32_t op) {
  const uint32_t lane = threadIdx.x;
  for (uint32_t r = 0; r < kRounds; ++r) {
    const uint32_t i = blockIdx.x * kRounds + r;
    const Case& c = cases[i];
    if (c.ended >> lane & 1u) return;
    uint32_t mask = c.mask[lane];
#ifdef WRONG_MASK  // a control: the lane 5 of each case leaves its group and calls for itself alone. Defined, but not what the case says
    if (mask & 32u) mask = lane == 5 ? 32u : mask & ~32u;
#endif
    if (!mask) continue;
    const uint64_t v = c.value[lane];
    const int p = c.predicate[lane];
    int same = int(kUnset);
    uint32_t a = kUnset;
    switch (op) {
      case ALL: a = uint32_t(__all_sync(mask, p)); break;
      case ANY: a = uint32_t(__any_sync(mask, p)); break;
      case UNI: a = uint32_t(__uni_sync(mask, p)); break;
      case BALLOT: a = __ballot_sync(mask, p); break;
      case ANY_U32: a = __match_any_sync(mask, uint32_t(v)); break;
      case ANY_U64: a = __match_any_sync(mask, (unsigned long long)v); break;
      case ANY_F32: a = __match_any_sync(mask, as<float>(uint32_t(v))); break;
      case ANY_F64: a = __match_any_sync(mask, as<double>(v)); break;
      case ALL_U32: a = __match_all_sync(mask, uint32_t(v), &same); break;
      case ALL_U64: a = __match_all_sync(mask, (unsigned long long)v, &same); break;
      case ALL_F32: a = __match_all_sync(mask, as<float>(uint32_t(v)), &same); break;
      case ALL_F64: a = __match_all_sync(mask, as<double>(v), &same); break;
    }
    // CUDA says of a vote and of pred only whether they are zero.
    out[64 * i + 2 * lane] = op <= UNI ? a != 0 : a;
    out[64 * i + 2 * lane + 1] = op >= ALL_U32 ? same != 0 : kUnset;
  }
}
