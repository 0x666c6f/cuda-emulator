// SPDX-License-Identifier: Apache-2.0
// A thread that comes late: it asks for the phase it arrived in, by the state of that arrival, when the others have already arrived in the next one. One source for nvcc and for tools/inline_ptx.py.
//   late CASES OUT      forms.inc comes from cases.py. -DSTALE: the control asks for the new phase with the old state
#include "common.h"
#include "forms.inc"

struct Turn { U ahead, bytes, drop; };                  // in the next phase: arrivals before the late thread asks, bytes that are expected, and how many drop out with them
struct Case { U n; Turn turn[kPhases]; };
constexpr U kUnset = 0xDEADBEEFu, kLate = 40;           // of another warp

__device__ inline L arrive(U word, U count, bool drop) {
  L state;
  if (drop) asm volatile("mbarrier.arrive_drop.shared::cta.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(count) : "memory");
  else asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(count) : "memory");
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
__device__ inline U waited(U form, U to, L wide, L state) {
  U yes = 2;
  switch (form) {
#define WAIT(i, ...) case i: __VA_ARGS__; break;
#include "forms.inc"
#undef WAIT
  }
  return yes;
}

__global__ void late(const Case* cases, U* all) {
  SHARED
  const U block = blockIdx.x, form = block / kCases, t = threadIdx.x;
  const Case& c = cases[block];
  U* out = all + block * kPhases * kWords;
  const U word = at(smem + 8);
  const L wide = (L)(uintptr_t)(smem + 8);
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(c.n) : "memory");
  __syncthreads();
  U n = c.n, left = c.n - 1;                            // that the first thread still owes in this phase
  L mine = 0, first = 0;
  if (t == kLate) mine = arrive(word, 1, false);
  __syncthreads();
  for (U p = 0; p < kPhases; ++p, out += kWords) {
    const Turn u = c.turn[p];
    if (!t) {
      first = arrive(word, left, false);
      if (p && c.turn[p - 1].bytes) asm volatile("mbarrier.complete_tx.shared::cluster.b64 [%0], %1;" : : "r"(word), "r"(c.turn[p - 1].bytes) : "memory");
      out[0] = ended(word, p & 1);                      // the end is seen before the next arrival
      if (u.bytes) asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(u.bytes) : "memory");
      if (u.ahead > u.drop) arrive(word, u.ahead - u.drop, false);
      if (u.drop) arrive(word, u.drop, true);
      out[1] = waited(form, word, wide, first);         // its own old state, behind its own new arrivals
    }
    __syncthreads();
    if (t == kLate) {
      out[2] = waited(form, word, wide, mine);          // late
      const L next = arrive(word, 1, false);
      out[3] = pending(next);
#ifdef STALE
      out[4] = waited(form, word, wide, mine);
#else
      out[4] = waited(form, word, wide, next);          // and not yet
#endif
      out[5] = waited(form, word, wide, mine);          // the old one still
      mine = next;
    }
    __syncthreads();
    left = n - 1 - u.ahead, n -= u.drop;
    // `left` is of the phase that goes on, which still counts those that have dropped out of the ones behind it
  }
  if (!t) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(word) : "memory");
}

int main(int argc, char** argv) {
  FILE* f = argc == 3 ? fopen(argv[1], "rb") : nullptr;
  std::vector<Case> cases(kForms * kCases);
  if (!f || fread(cases.data(), sizeof(Case), cases.size(), f) != cases.size() || fclose(f)) return 2;
  Gpu<Case> in(cases);
  Gpu<U> out(std::vector<U>(cases.size() * kPhases * kWords, kUnset));
  launch(U(cases.size()), 64, 1, 64, late, in.p, out.p);
  f = fopen(argv[2], "wb");
  if (!f) return 3;
  save(f, out.back());
  return fclose(f) ? 5 : 0;
}
