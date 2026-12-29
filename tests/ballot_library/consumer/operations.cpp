// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_ALL_SYNC
#define CUDA_EMU_SHFL_SYNC
#define CUDA_EMU_SHFL_DOWN_SYNC
#include "operations.h"

#include <string.h>

#include "cuda_builtins.h"

namespace {
template <class V>
uint32_t shuffled(Op op, uint32_t mask, uint32_t word, uint32_t by) {
  V v;
  memcpy(&v, &word, 4);
  const V r = op == kXor ? __shfl_xor_sync(mask, v, by) : op == kUp ? __shfl_up_sync(mask, v, by) : op == kIndex ? __shfl_sync(mask, v, by) : __shfl_down_sync(mask, v, by);
  memcpy(&word, &r, 4);
  return word;
}
}  // namespace

JOINED(SIDE) {
  switch (op) {
    case kAny: return uint32_t(__any_sync(mask, int(word)));
    case kAll: return uint32_t(__all_sync(mask, int(word)));
    case kBallot: return __ballot_sync(mask, word != 0);
    default: return type == kInt ? shuffled<int>(op, mask, word, by) : type == kUnsigned ? shuffled<uint32_t>(op, mask, word, by) : shuffled<float>(op, mask, word, by);
  }
}
