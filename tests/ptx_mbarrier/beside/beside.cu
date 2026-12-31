// SPDX-License-Identifier: Apache-2.0
// Eight barriers side by side that all wait for bytes. These come in a drawn order, by complete_tx and by bulk copies, and at some barriers an arrival comes after them. One source for nvcc and for tools/inline_ptx.py.
//   beside CASES OUT      -DSWAPPED: the control does everything at the barrier next to the one that is meant
#include "common.h"

constexpr U kBars = 8, kRounds = 4, kSteps = 32, kWords = 34, kPiece = 256, kTries = 1u << 20;
enum { NOTHING, COMPLETE, COPY, ARRIVE };
struct Bar { U n, late, bytes; };                       // arrivals that are expected, whether one of them is a step, and all bytes of the phase
struct Step { U what, bar, bytes, thread; };
struct Round { Bar bar[kBars]; Step step[kSteps]; };
struct Case { Round round[kRounds]; };
#ifdef SWAPPED
constexpr U kSwap = 1;
#else
constexpr U kSwap = 0;
#endif

__device__ inline void arrive(U word, U count) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" : : "r"(word), "r"(count) : "memory"); }
__device__ inline U ended(U word, U parity) {
  U yes;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "r"(parity) : "memory");
  return yes;
}

__global__ void beside(const Case* cases, const Byte* in, U* all) {
  SHARED
  const U t = threadIdx.x, block = blockIdx.x;
  const Case& c = cases[block];
  L* const m = (L*)smem;
  Byte* const landing = smem + 128;
  U* out = all + block * kRounds * kWords;
  if (!t)
    for (U i = 0; i < kBars; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(at(m + (i ^ kSwap))), "r"(c.round[0].bar[i].n) : "memory");
  __syncthreads();
  for (U r = 0; r < kRounds; ++r, out += kWords) {
    const U parity = r & 1;
    if (!t)
      for (U j = 0; j < kBars; ++j) {
        const U i = j ^ (block + r) % kBars;  // so some expect their bytes before the barrier above, and some after it
        const Bar b = c.round[r].bar[i];
        const U word = at(m + (i ^ kSwap));
        asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(b.bytes) : "memory");
        if (b.n > b.late) arrive(word, b.n - b.late);
      }
    __syncthreads();
    for (U k = 0; k < kSteps; ++k) {
      const Step s = c.round[r].step[k];
      if (s.what != NOTHING && t == s.thread) {
        const U word = at(m + (s.bar ^ kSwap));
        if (s.what == COMPLETE) asm volatile("mbarrier.complete_tx.shared::cta.b64 [%0], %1;" : : "r"(word), "r"(s.bytes) : "memory");
        if (s.what == ARRIVE) arrive(word, 1);
        if (s.what == COPY) {  // the last step of its barrier, which tells when the bytes are there
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       : : "r"(at(landing + s.bar * kPiece)), "l"(in + ((block * kRounds + r) * kBars + s.bar) % 1024 * 16), "r"(s.bytes), "r"(word) : "memory");
          for (U i = 0; i < kTries && !ended(word, parity); ++i) {}
        }
      }
      __syncthreads();
      if (!t) {
        U seen = 0;
        for (U i = 0; i < kBars; ++i) seen |= ended(at(m + i), parity) << i;
        out[k] = seen;
      }
      __syncthreads();
    }
    if (!t) {  // what the copies have brought
      U sum = 0;
      for (U k = 0; k < kSteps; ++k) {
        const Step s = c.round[r].step[k];
        if (s.what == COPY)
          for (U i = 0; i < s.bytes / 4; ++i) sum = sum * 33 + ((U*)(landing + s.bar * kPiece))[i];
      }
      out[kSteps] = sum;
    }
    __syncthreads();
  }
  if (!t) for (U i = 0; i < kBars; ++i) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(at(m + i)) : "memory");
}

int main(int argc, char** argv) {
  FILE* f = argc == 3 ? fopen(argv[1], "rb") : nullptr;
  std::vector<Case> cases;
  for (Case c; f && fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  if (cases.empty() || fclose(f)) return 2;
  std::vector<Byte> bytes(1024 * 16 + kPiece);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = Byte(i * 7 + (i >> 8) * 31 + 1);
  Gpu<Case> in(cases);
  Gpu<Byte> from(bytes);
  Gpu<U> out(std::vector<U>(cases.size() * kRounds * kWords, 0xDEADBEEFu));
  launch(U(cases.size()), 64, 1, 128 + kBars * kPiece, beside, in.p, from.p, out.p);
  f = fopen(argv[2], "wb");
  if (!f) return 3;
  save(f, out.back());
  return fclose(f) ? 5 : 0;
}
