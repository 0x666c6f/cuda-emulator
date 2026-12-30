// SPDX-License-Identifier: Apache-2.0
// One reduction over the lanes of a mask, some of which have ended, by the cases of check.py. nvcc compiles this for a GPU, and the host compiler for the emulator or for reference.h.
#pragma once
#include <stdint.h>

/* One call of each lane. mask 0: this lane does not call. Bit i of `ended`: lane i has ended before it. */
struct Case {
  uint32_t mask[32], value[32], ended;
};
constexpr uint32_t kRounds = 4, kUnset = 0xDEADBEEFu;  // a block has one warp, and four cases in turn
enum Op { AND, OR, XOR, ADD_U32, ADD_S32, MIN_U32, MIN_S32, MAX_U32, MAX_S32, OPS };

__global__ void reduce(const Case* cases, uint32_t* out, uint32_t op) {
  const uint32_t lane = threadIdx.x;
  for (uint32_t r = 0; r < kRounds; ++r) {
    const uint32_t i = blockIdx.x * kRounds + r, m = cases[i].mask[lane], v = cases[i].value[lane];
    const bool ended = cases[i].ended >> lane & 1u;
#ifndef ENDED_TAKE_PART  // the control: such a lane goes on and gives its value too, and only its own answer is left out
    if (ended) return;
#endif
    if (!m) continue;
    uint32_t a = kUnset;
    switch (op) {
      case AND: a = __reduce_and_sync(m, v); break;
      case OR: a = __reduce_or_sync(m, v); break;
      case XOR: a = __reduce_xor_sync(m, v); break;
      case ADD_U32: a = __reduce_add_sync(m, v); break;
      case ADD_S32: a = uint32_t(__reduce_add_sync(m, int(v))); break;
      case MIN_U32: a = __reduce_min_sync(m, v); break;
      case MIN_S32: a = uint32_t(__reduce_min_sync(m, int(v))); break;
      case MAX_U32: a = __reduce_max_sync(m, v); break;
      case MAX_S32: a = uint32_t(__reduce_max_sync(m, int(v))); break;
    }
    if (!ended) out[32 * i + lane] = a;
  }
}
