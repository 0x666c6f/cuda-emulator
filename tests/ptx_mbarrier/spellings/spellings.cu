// SPDX-License-Identifier: Apache-2.0
// Each spelling of an instruction at an mbarrier in the same small story of two phases, at the block's own barrier or at that of the other block of its cluster. One source for nvcc and for tools/inline_ptx.py.
//   spellings CASES OUT      forms.inc comes from cases.py. -DWRONG_PHASE: the control
#include "common.h"
#include "forms.inc"

struct Case { U n, c, before, k, parity; };
constexpr U kUnset = 0xDEADBEEFu;

/* What looks on is written the same way for each: spellings that other tests hold to a GB10. */
__device__ inline U ended(U word, U parity) {
  U yes;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "r"(parity) : "memory");
  return yes;
}
__device__ inline U looked(U word, U parity) {
  const U yes = ended(word, parity);  // the control too must see the end of a phase before the next arrival
#ifdef WRONG_PHASE
  return ended(word, parity ^ 1);
#else
  return yes;
#endif
}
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
__device__ inline void bytes_more(U word, U n) { if (n) asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(n) : "memory"); }
__device__ inline void bytes_less(U word, U n) { if (n) asm volatile("mbarrier.complete_tx.shared::cluster.b64 [%0], %1;" : : "r"(word), "r"(n) : "memory"); }

__device__ inline L act(U form, U to, L wide, U c, U k) {
  L state = 0;
  switch (form) {
#define WAIT(i, ...)
#define DO(i, ...) case i: __VA_ARGS__; break;
#include "forms.inc"
#undef WAIT
#undef DO
  }
  return state;
}
__device__ inline U waited(U form, U to, L wide, L state, U parity) {
  U yes = 2;
  switch (form) {
#define DO(i, ...)
#define WAIT(i, ...) case i: __VA_ARGS__; break;
#include "forms.inc"
#undef WAIT
#undef DO
  }
#ifdef WRONG_PHASE
  yes = ended(to, parity ^ 1);
#endif
  return yes;
}

__global__ void story(const Case* cases, U* all) {
  SHARED
  const U block = blockIdx.x, form = block / kCases, t = threadIdx.x;
  const Case c = cases[block];
  const Form f = form_of(form);
  U* const out = all + block * kWords;
  const U word = at(smem + 8);
  U q = c.parity;
  if (!t) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(c.n) : "memory");
    if (q) arrive(word, c.n), ended(word, 0);  // so the story starts in the second phase
  }
  if (f.kind == 2) {
    if (!t) {
      const L wide = (L)(uintptr_t)(smem + 8);
      const L first = arrive(word, 1);
      out[0] = pending(first);
      out[1] = waited(form, word, wide, first, q);  // too early
      out[2] = looked(word, q ^ 1);                 // the phase before
      bytes_more(word, c.k);
      arrive(word, c.n - 1);
      out[3] = waited(form, word, wide, first, q);  // all are there, the bytes are not
      bytes_less(word, c.k);
      out[4] = waited(form, word, wide, first, q);
      ended(word, q);
      const L second = arrive(word, 1);
      out[5] = pending(second);
      out[6] = waited(form, word, wide, second, q ^ 1);
      arrive(word, c.n - 1);
      out[7] = waited(form, word, wide, second, q ^ 1);
      ended(word, q ^ 1);
    }
  } else {
    if (!t) bytes_more(word, c.before);
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (!t) {
      // The other block does the same at this one's barrier, with the numbers of this block.
      const U other = block ^ 1u;
      const Case o = f.remote ? cases[other] : c;
      Byte* const to = f.remote ? (Byte*)__cluster_map_shared_rank(smem + 8, __clusterRelativeBlockRank() ^ 1u) : smem + 8;
      const L state = act(form, at(to), (L)(uintptr_t)to, o.c, o.k);
      if (f.kind == 0 && !f.remote) out[0] = pending(state);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (!t) {
      const U bytes = c.before + f.sign * c.k;
      out[1] = looked(word, q);
      out[2] = looked(word, q ^ 1);
      const U left = pending(arrive(word, 1));
      out[3] = left;
      if (left > 1) arrive(word, left - 1);
      out[4] = looked(word, q);
      if (bytes > 1) bytes_less(word, bytes - 1), out[5] = looked(word, q);
      if (bytes) bytes_less(word, 1), out[6] = looked(word, q);
      const U next = pending(arrive(word, 1));
      out[7] = next;
      if (next > 1) arrive(word, next - 1);
      out[8] = looked(word, q ^ 1);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (!t) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(word) : "memory");
}

int main(int argc, char** argv) {
  FILE* f = argc == 3 ? fopen(argv[1], "rb") : nullptr;
  std::vector<Case> cases(kForms * kCases);
  if (!f || fread(cases.data(), sizeof(Case), cases.size(), f) != cases.size() || fclose(f)) return 2;
  Gpu<Case> in(cases);
  Gpu<U> out(std::vector<U>(cases.size() * kWords, kUnset));
  launch(U(cases.size()), 32, 2, 64, story, in.p, out.p);
  f = fopen(argv[2], "wb");
  if (!f) return 3;
  save(f, out.back());
  return fclose(f) ? 5 : 0;
}
