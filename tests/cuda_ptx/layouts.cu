// SPDX-License-Identifier: Apache-2.0
// Barriers of both layouts, side by side: the states, each way to wait with the report of the phase, bulk copies and cp.async, and all lanes of a block at one barrier.
// The same source runs on a GB10 with nvcc and through tools/inline_ptx.py. layouts OUT
#include "../ptx_bulk/common.h"

#define WAITS(HOW, HINT, PARITY)                                                                                                                                                        \
  asm volatile("{ .reg .pred p; .reg .pred q; mbarrier." HOW ".phase_type::primary.shared::cta.b64 p|q, [%2], %3" HINT "; selp.b32 %0, 1, 0, p; selp.b32 %1, 1, 0, q; }"                 \
               : "=r"(done), "=r"(seen) : "r"(word), PARITY : "memory"); keep(done | seen << 1);                                                                                        \
  asm volatile("{ .reg .pred p; .reg .pred q; .reg .b8 v; mbarrier." HOW ".phase_type::primary.acquire.cta.shared::cta.b64 p|q, v, [%3], %4" HINT                                       \
               "; selp.b32 %0, 1, 0, p; selp.b32 %1, 1, 0, q; cvt.u32.u8 %2, v; }" : "=r"(done), "=r"(seen), "=r"(value) : "r"(word), PARITY : "memory"); keep(done | seen << 1 | value << 2); \
  asm volatile("{ .reg .pred p; mbarrier." HOW ".phase_type::primary.relaxed.cluster.shared::cta.b64 p, [%1], %2" HINT "; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(word), PARITY : "memory"); keep(done);
#define CONDITIONAL(HOW, HINT)                                                                                                                                                          \
  asm volatile("{ .reg .pred p; mbarrier." HOW ".parity.phase_type::conditional.acquire.cta.shared::cta.b64 p, [%1], %2" HINT "; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(word), "r"(parity) : "memory"); keep(done);

// One lane, and what it draws: arrivals, lanes that drop out, bytes expected and complete, in any order that PTX has a meaning for.
__global__ void walk(U* out) {
  SHARED
  if (threadIdx.x) return;
  const U word = at(smem) + 8, one = blockIdx.x & 1;  // layout v1 in every other block
  U n = blockIdx.x * 1024, end = n + 1024, done, seen, value;
  const auto keep = [&](U x) { if (n < end) out[n++] = x; };
  Random r{blockIdx.x >> 1};  // both layouts draw alike
  const U sizes[8] = {1, 2, 3, 32, 255, 256, 510, 511};
  U expected = blockIdx.x < 16 ? sizes[blockIdx.x >> 1] : 1 + r.below(511), missing = expected, parity = 0, bytes = 0;
  if (one) asm volatile("mbarrier.init.layout::v1.shared.b64 [%0], %1;" : : "r"(word), "r"(expected) : "memory");
  else asm volatile("mbarrier.init.layout::v0.shared.b64 [%0], %1;" : : "r"(word), "r"(expected) : "memory");
  for (U k = 0; k < 28; ++k) {
    L state = 0;
    U what = r.below(5), count = r.below(3) ? 1 + r.below(missing) : missing, some = 16 * (1 + r.below(r.below(4) ? 64 : 60000));
    if (!missing) what = 4;
    if (what == 1 && expected <= count) what = 0;
    if (what == 0) { asm volatile("mbarrier.arrive.shared.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(count) : "memory"); missing -= count; }
    if (what == 1) { asm volatile("mbarrier.arrive_drop.shared.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(count) : "memory"); missing -= count, expected -= count; }
    if (what == 2 && bytes + some > 0xFFFFF) what = 3;
    if (what == 2) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(some) : "memory"); missing--, bytes += some; }
    if (what == 3 && missing) { asm volatile("mbarrier.expect_tx.shared.b64 [%0], 16;" : : "r"(word) : "memory"); bytes += 16; }
    if (what == 4) {
      const U part = missing && bytes ? 1 + r.below(bytes) : bytes;
      if (part) asm volatile("mbarrier.complete_tx.shared.b64 [%0], %1;" : : "r"(word), "r"(part) : "memory");
      bytes -= part;
    }
    keep(what), keep(U(state >> 32) & 0xFFFFF800u);  // the arrivals and the phase: what lies below them is open
    if (what < 3) {
      WAITS("test_wait", "", "l"(state))
      WAITS("try_wait", "", "l"(state))
      WAITS("try_wait", ", 20", "l"(state))
    }
    WAITS("test_wait.parity", "", "r"(parity))
    WAITS("try_wait.parity", "", "r"(parity))
    WAITS("try_wait.parity", ", 20", "r"(parity))
    CONDITIONAL("test_wait", "") CONDITIONAL("try_wait", "") CONDITIONAL("try_wait", ", 20")
    if (!missing && !bytes) parity ^= 1, missing = expected;
  }
  asm volatile("{ .reg .pred p; mbarrier.check_layout.layout::v1.shared::cta.b64 p, [%1]; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(word) : "memory"); keep(done);
  asm volatile("{ .reg .pred p; mbarrier.check_layout.layout::v0.shared::cta.b64 p, [%1]; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(word) : "memory"); keep(done);
  asm volatile("mbarrier.inval.shared.b64 [%0];" : : "r"(word) : "memory");
}

// All lanes, four phases: one brings bytes by a bulk copy, each brings some by cp.async, and all wait for both.
__global__ void meet(const Byte* in, U* out) {
  SHARED
  const U word = at(smem), other = word + 8, lane = threadIdx.x, one = blockIdx.x & 1;
  if (!lane) {
    if (one) asm volatile("mbarrier.init.layout::v1.shared.b64 [%0], %1; mbarrier.init.layout::v1.shared.b64 [%2], %1;" : : "r"(word), "r"(blockDim.x), "r"(other) : "memory");
    else asm volatile("mbarrier.init.layout::v0.shared.b64 [%0], %1; mbarrier.init.layout::v0.shared.b64 [%2], %1;" : : "r"(word), "r"(blockDim.x), "r"(other) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  __syncthreads();
  for (U phase = 0; phase < 4; ++phase) {
    const U parity = phase & 1, bytes = 1024;
    const L from = (L)(in + blockIdx.x * 64 + phase * 2048);
    U done = 0, seen, value = 0;
    if (!lane) {
      asm volatile("mbarrier.expect_tx.shared.b64 [%0], %1;" : : "r"(word), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" : : "r"(at(smem + 128)), "l"(from), "r"(bytes), "r"(word) : "memory");
    }
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" : : "r"(at(smem + 2048 + 16 * lane)), "l"(from + 1024 + 16 * (blockDim.x - 1 - lane)) : "memory");
    asm volatile("cp.async.mbarrier.arrive.shared.b64 [%0];" : : "r"(other) : "memory");
    asm volatile("mbarrier.arrive.shared.b64 _, [%0]; mbarrier.arrive.shared.b64 _, [%1];" : : "r"(word), "r"(other) : "memory");
    for (const U b : {word, other})
      do asm volatile("{ .reg .pred p; .reg .pred q; .reg .b8 v; mbarrier.try_wait.parity.phase_type::primary.acquire.cta.shared::cta.b64 p|q, v, [%3], %4; selp.b32 %0, 1, 0, p; selp.b32 %1, 1, 0, q; cvt.u32.u8 %2, v; }"
                      : "=r"(done), "=r"(seen), "=r"(value) : "r"(b), "r"(parity) : "memory");
      while (!done);
    U sum = seen + value;
    for (U i = 0; i < bytes / 4; ++i) sum = sum * 33 + ((U*)(smem + 128))[(i + lane) % (bytes / 4)];
    for (U i = 0; i < 4; ++i) sum = sum * 33 + ((U*)(smem + 2048))[(lane * 4 + i + 7) % (4 * blockDim.x)];
    U met;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.phase_type::conditional.relaxed.cta.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(met) : "r"(other), "r"(parity) : "memory");
    out[((blockIdx.x * blockDim.x + lane) * 4 + phase) * 2] = sum, out[((blockIdx.x * blockDim.x + lane) * 4 + phase) * 2 + 1] = met | seen << 1 | value << 2;
    __syncthreads();
  }
}

int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "wb") : nullptr;
  if (!f) return 2;
  Gpu<U> walked(512 * 1024);
  launch(512, 32, 1, 64, walk, walked.p);
  save(f, walked.back());
  std::vector<Byte> bytes(65536);
  Random r{11};
  for (Byte& b : bytes) b = Byte(r.next() >> 13);
  Gpu<Byte> in(bytes);
  Gpu<U> out(32 * 64 * 8);
  launch(32, 64, 1, 4096, meet, in.p, out.p);
  save(f, out.back());
  return fclose(f) ? 5 : 0;
}
