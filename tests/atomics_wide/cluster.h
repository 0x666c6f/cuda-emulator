// SPDX-License-Identifier: Apache-2.0
// Each atomic on the shared memory of the block itself, and on that of the other block of its cluster. nvcc compiles this for a GPU, and the host compiler for the emulator.
// FUNCTIONS is the calls.h with the functions: of this directory, or of ../atomics with -DNARROW.
#pragma once
#ifdef NARROW
#include "../atomics/calls.h"
typedef uint64_t Word;
struct Answer { Word before, behind; };
#define HAS(f) true
#else
#include "calls.h"
typedef Words Word;
#ifdef __CUDACC__
#define HAS(f) in_shared(f)
#else
#define HAS(f) (in_shared(f) && f != 1 && f != 3)  // the pairs of 16 bits stop there
#endif
#endif
constexpr uint32_t kLanes = 256, kClusters = 32, kInputs = kLanes * 2 * kClusters;

extern __shared__ __align__(16) uint8_t smem[];
template <int F>
__global__ void both(const Input* in, Answer* own, Answer* other) {
  const uint32_t rank = __clusterRelativeBlockRank(), i = blockIdx.x * kLanes + threadIdx.x;
  Word* const mine = (Word*)smem + threadIdx.x;
  Word* const theirs = (Word*)__cluster_map_shared_rank(mine + kLanes, 1 - rank);
  __cluster_barrier_arrive();  // nor has one that has not started
  __cluster_barrier_wait();
  memcpy(mine, &in[i].word, sizeof(Word));
  memcpy(theirs, &in[i].word, sizeof(Word));
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  own[i].before = called(F, mine, in[i]);
  other[i].before = called(F, theirs, in[i]);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  memcpy(&own[i].behind, mine, sizeof(Word));
  memcpy(&other[i].behind, theirs, sizeof(Word));
  __cluster_barrier_arrive();  // a block that has ended has no shared memory
  __cluster_barrier_wait();
}

static const char* const kNames[] = {NAMES};
#undef CALL
constexpr int kFunctions = sizeof kNames / sizeof *kNames;
template <int F, class Run>
int each(const Run& run) {
  if constexpr (F == kFunctions) return 0;
  else {
    int unlike = 0;
    if constexpr (HAS(F)) unlike = run(both<F>, kNames[F]);
    return unlike + each<F + 1>(run);
  }
}
