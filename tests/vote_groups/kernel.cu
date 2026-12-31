// SPDX-License-Identifier: Apache-2.0
// Scattered groups of a warp at different votes at the same time: __all_sync, __any_sync, __uni_sync and __ballot_sync, one to three in each group. One source for nvcc and for the emulator.
#include <stdint.h>
struct Lane { uint32_t mask, op[3]; int32_t yes[3]; uint32_t alone; };  // alone: two bits for each vote, how many the lane has by itself before it. mask 0: a lane that does not vote. op 4: the group has no vote left
constexpr uint32_t kLanes = 64, kWords = 5, kUnset = 0xDEADBEEFu;       // two warps, and for each lane three answers, the sum of the votes by itself and a guard

__global__ void votes(const Lane* lanes, uint32_t* out) {
  const uint32_t at = blockIdx.x * kLanes + threadIdx.x;
  const Lane& me = lanes[at];
  uint32_t mask = me.mask;
#ifdef WRONG_MASK  // the control: lane 5 of each warp leaves its group and votes alone. Defined, but not what the case says
  if (mask & 32u) mask = threadIdx.x % 32 == 5 ? 32u : mask & ~32u;
#endif
  if (!mask) return;
  uint32_t sum = 0;
  for (uint32_t r = 0; r < 3 && me.op[r] < 4; ++r) {
    const int yes = me.yes[r];
    uint32_t a;
    for (uint32_t k = me.alone >> 2 * r & 3u; k; --k) sum += __ballot_sync(1u << threadIdx.x % 32, yes) >> threadIdx.x % 32;  // so it comes late, and its group waits while others are done
    out[at * kWords + 3] = sum;
    switch (me.op[r]) {  // each vote at a place of its own, so the groups of a warp are apart here. CUDA says of the first three only whether they are zero
      case 0: a = __all_sync(mask, yes) != 0; break;
      case 1: a = __any_sync(mask, yes) != 0; break;
      case 2: a = __uni_sync(mask, yes) != 0; break;
      case 3: a = __ballot_sync(mask, yes); break;
      default: return;
    }
    out[at * kWords + r] = a;
  }
}
