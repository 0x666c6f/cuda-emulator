// SPDX-License-Identifier: Apache-2.0
// A barrier is made invalid and set up again with another count, again and again, right between two that are in use, and another one right between words of data. One source for nvcc and for tools/inline_ptx.py.
//   neighbor CASES OUT      -DFORGETS: the control sets the barrier below up again too, so it forgets its arrivals
#include "common.h"

constexpr U kRounds = 6, kWords = 12, kUnset = 0xDEADBEEFu, kOther = 40;  // a thread of another warp sets up again
struct Side { U arrived, drop, bytes; };                                   // of a neighbor, before the barrier between them is set up again
struct Round { Side side[2]; U count[2], again[2]; };                      // the new counts, and how many arrivals are there when they are made invalid
struct Case { U n[2]; Round round[kRounds]; };
enum { GUARD0, LOW, MID, HIGH, GUARD1, ALONE, GUARD2, SLOTS };

__device__ inline void setup(U word, U n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(n) : "memory"); }
__device__ inline void retire(U word) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(word) : "memory"); }
__device__ inline L arrive(U word, U count) {
  L state;
  asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(count) : "memory");
  return state;
}
__device__ inline U pending(L state) {
  U n;
  asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(n) : "l"(state));
  return n;
}
__device__ inline U ended(U word, U parity) {
  U yes;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "r"(parity) : "memory");
  return yes;
}
/* One arrival tells how many are missing, and the others follow. */
__device__ inline U fill(U word) {
  const U n = pending(arrive(word, 1));
  if (n > 1) arrive(word, n - 1);
  return n;
}

__global__ void neighbors(const Case* cases, U* all) {
  SHARED
  const U t = threadIdx.x;
  const Case& c = cases[blockIdx.x];
  U* out = all + blockIdx.x * kRounds * kWords;
  L* const m = (L*)smem;
  const auto slot = [&](U i) { return at(m + i); };
  const auto guard = [&](U i) { return 0x9E3779B97F4A7C15ull * (blockIdx.x * SLOTS + i + 1); };
  if (!t) {
    for (U g : {GUARD0, GUARD1, GUARD2}) m[g] = guard(g);
    setup(slot(LOW), c.n[0]), setup(slot(HIGH), c.n[1]), setup(slot(MID), 3), setup(slot(ALONE), 3);
  }
  __syncthreads();
  for (U r = 0; r < kRounds; ++r, out += kWords) {
    const Round& o = c.round[r];
    const U parity = r & 1;
    if (!t)
      for (U i = 0; i < 2; ++i) {
        const U word = slot(i ? HIGH : LOW);
        const Side s = o.side[i];
        if (s.arrived > s.drop) arrive(word, s.arrived - s.drop);
        if (s.drop) asm volatile("mbarrier.arrive_drop.shared::cta.b64 _, [%0], %1;" : : "r"(word), "r"(s.drop) : "memory");
        if (s.bytes) asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(s.bytes) : "memory");
      }
    __syncthreads();
    if (t == kOther) {
      retire(slot(MID)), setup(slot(MID), o.count[0]);
      retire(slot(ALONE)), setup(slot(ALONE), o.count[1]);
#ifdef FORGETS
      const Side s = o.side[0];
      U now = c.n[0];
      for (U k = 0; k <= r; ++k) now -= c.round[k].side[0].drop;
      if (!s.bytes && !parity) retire(slot(LOW)), setup(slot(LOW), now);  // only in a phase of parity 0, as a new barrier starts there
#endif
    }
    __syncthreads();
    if (!t) {
      U same = 0, seen = 0;
      for (U g : {GUARD0, GUARD1, GUARD2}) same = same << 1 | U(m[g] == guard(g));
      for (U i : {LOW, MID, HIGH, ALONE})
        for (U p : {0u, 1u}) seen = seen << 1 | ended(slot(i), p);
      out[0] = same, out[1] = seen;
      for (U i = 0; i < 2; ++i) {
        const U word = slot(i ? HIGH : LOW), bytes = o.side[i].bytes;
        out[2 + 3 * i] = fill(word);
        out[3 + 3 * i] = ended(word, parity);
        if (bytes) asm volatile("mbarrier.complete_tx.shared::cluster.b64 [%0], %1;" : : "r"(word), "r"(bytes) : "memory");
        out[4 + 3 * i] = ended(word, parity);
      }
      for (U i = 0; i < 2; ++i) {
        const U word = slot(i ? ALONE : MID);
        out[8 + 2 * i] = fill(word);
        out[9 + 2 * i] = ended(word, 0);
        if (o.again[i]) arrive(word, o.again[i]);  // left behind in the phase that goes on
      }
    }
    __syncthreads();
  }
  if (!t) for (U i : {LOW, MID, HIGH, ALONE}) retire(slot(i));
}

int main(int argc, char** argv) {
  FILE* f = argc == 3 ? fopen(argv[1], "rb") : nullptr;
  std::vector<Case> cases;
  for (Case c; f && fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  if (cases.empty() || fclose(f)) return 2;
  Gpu<Case> in(cases);
  Gpu<U> out(std::vector<U>(cases.size() * kRounds * kWords, kUnset));
  launch(U(cases.size()), 64, 1, SLOTS * 8, neighbors, in.p, out.p);
  f = fopen(argv[2], "wb");
  if (!f) return 3;
  save(f, out.back());
  return fclose(f) ? 5 : 0;
}
