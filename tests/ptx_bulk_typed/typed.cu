// SPDX-License-Identifier: Apache-2.0
// st.async with a type and the 64-bit additions of red.async: each lane sends what it has in registers into the next block of its cluster. One source for nvcc and for tools/inline_ptx.py.
//   typed VALUES OUT      forms.inc and VALUES come from cases.py
#include "common.h"
#include "forms.inc"

constexpr U kGuard = 16;  // words in front of the slots of the lanes, and behind them

__device__ inline U ended(U word, U parity) {
  U yes;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "r"(parity) : "memory");
  return yes;
}

__global__ void typed(const U* values, U* all) {
  SHARED
  const U block = blockIdx.x, form = block / kSize, rank = __clusterRelativeBlockRank(), next = (rank + 1) % kSize, t = threadIdx.x, mine = at(smem);
  U* const place = (U*)(smem + 64);
  const auto there = [&](void* p) { return at(__cluster_map_shared_rank(p, next)); };
  if (!t) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(mine) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  for (U round = 0; round < kRounds; round++) {
    for (U i = t; i < kPlace; i += kLanes) place[i] = 0xA5A50000u + round * 256 + i;
    // 16 bytes more than the lanes bring: so the phase cannot end before this block brings them itself.
    if (!t) asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;" : : "r"(mine), "r"(kLanes * kBytes[form] + 16) : "memory");
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    const U* const v = values + ((block * kRounds + round) * kLanes + t) * 4;
    const U slot = form < kStores ? t : t % 8, to = there(place + kGuard + slot * 4) - 16, word = there(smem);
    switch (form) {
#define SEND(i, ...) case i: __VA_ARGS__; break;
#include "sends.inc"
#undef SEND
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    U* const out = all + (block * kRounds + round) * (kPlace + 4);
    const U early = ended(mine, round & 1);
    __syncthreads();
    if (!t) asm volatile("mbarrier.complete_tx.shared::cluster.b64 [%0], 16;" : : "r"(mine) : "memory");
    while (!ended(mine, round & 1)) {}
    for (U i = t; i < kPlace; i += kLanes) out[i] = place[i];
    if (!t) out[kPlace] = early, out[kPlace + 1] = 1;
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
  }
}

int main(int argc, char** argv) {
  std::vector<U> values(kForms * kSize * kRounds * kLanes * 4);
  FILE* f = argc == 3 ? fopen(argv[1], "rb") : nullptr;
  if (!f || fread(values.data(), 4, values.size(), f) != values.size() || fclose(f)) return 2;
  Gpu<U> in(values);
  Gpu<U> out(std::vector<U>(kForms * kSize * kRounds * (kPlace + 4), 0xDEADBEEFu));
  launch(kForms * kSize, kLanes, kSize, 64 + kPlace * 4, typed, in.p, out.p);
  f = fopen(argv[2], "wb");
  if (!f) return 3;
  save(f, out.back());
  return fclose(f) != 0;
}
