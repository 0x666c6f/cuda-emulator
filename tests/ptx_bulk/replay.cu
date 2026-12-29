// SPDX-License-Identifier: Apache-2.0
// Bulk copies, bulk reductions and the transactions of an mbarrier. The same source runs on a GB10 with nvcc (README.md) and through tools/inline_ptx.py.
//   replay states|copies|reductions|cluster OUT
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define SHARED extern __shared__ __align__(128) unsigned char smem[];
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#define SHARED unsigned char* const smem = emu::B.sm;
#endif

typedef uint32_t U;
typedef uint64_t L;
typedef unsigned char Byte;
__device__ inline U at(const void* p) { return (U)__cvta_generic_to_shared(p); }

struct Random {
  L s;
  __host__ __device__ L next() {
    L z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  __host__ __device__ U below(U n) { return U((next() >> 32) * n >> 32); }
};

/* ---- one lane at one mbarrier: what each instruction gives, over drawn programs that PTX defines ---- */

constexpr U kSteps = 48, kPrograms = 4096;
struct Step {
  U what, n;
};
struct Seen {
  L state;
  U pending, yes;
};
__global__ void states(const Step* all, Seen* out) {
  SHARED
  if (threadIdx.x) return;
  const U a = at(smem);
  const L generic = (L)(uintptr_t)smem;
  L state = 0;
  for (U i = 0; i < kSteps; i++) {
    const Step o = all[blockIdx.x * kSteps + i];
    L s = 0;
    U yes = 2, pending;
    switch (o.what) {
      case 0: asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(a), "r"(o.n) : "memory"); break;
      case 1: asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(s) : "r"(a) : "memory"); state = s; break;
      case 2: asm volatile("mbarrier.arrive.release.cluster.shared::cta.b64 %0, [%1], %2;" : "=l"(s) : "r"(a), "r"(o.n) : "memory"); state = s; break;
      case 3: asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" : : "r"(a), "r"(o.n) : "memory"); break;
      case 4: asm volatile("mbarrier.complete_tx.shared::cluster.b64 [%0], %1;" : : "r"(a), "r"(o.n) : "memory"); break;
      case 5: asm volatile("mbarrier.arrive.expect_tx.b64 %0, [%1], %2;" : "=l"(s) : "l"(generic), "r"(o.n) : "memory"); state = s; break;
      case 6: asm volatile("mbarrier.arrive_drop.relaxed.cta.shared::cta.b64 %0, [%1];" : "=l"(s) : "r"(a) : "memory"); state = s; break;
      case 7: asm volatile("mbarrier.arrive_drop.shared.b64 %0, [%1], %2;" : "=l"(s) : "r"(a), "r"(o.n) : "memory"); state = s; break;
      case 8: asm volatile("mbarrier.arrive_drop.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;" : "=l"(s) : "r"(a), "r"(o.n) : "memory"); state = s; break;
      case 9: asm volatile("{ .reg .pred p; mbarrier.test_wait.acquire.cta.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(a), "l"(state) : "memory"); break;
      case 10: asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(a), "r"(o.n) : "memory"); break;
      case 11: asm volatile("{ .reg .pred p; mbarrier.try_wait.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "l"(generic), "l"(state) : "memory"); break;
      case 12: asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 100; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(a), "r"(o.n) : "memory"); break;
      case 13: asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(a) : "memory"); break;
    }
    asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(pending) : "l"(s));
    Seen& to = out[blockIdx.x * kSteps + i];
    to.state = s, to.pending = pending, to.yes = yes;
  }
}
// The rule once more, to draw only programs without what traps or is undefined: no more arrivals than are missing, at most 2^20 - 1 bytes too few or too many, and
// a wait that sees the end of a phase before the next arrival.
std::vector<Step> programs() {
  constexpr int most = (1 << 20) - 1;
  std::vector<Step> all;
  for (U p = 0; p < kPrograms; p++) {
    Random r{p};
    const U kinds[] = {1, 1, 2, 3 + r.below(18), 1 + r.below(U(most))};
    int expected = int(kinds[r.below(5)]), missing = expected, bytes = 0;
    U parity = 0;
    bool unseen = false;
    all.push_back({0, U(expected)});
    for (U i = 1; i < kSteps; i++) {
      if (i == kSteps - 1) { all.push_back({13, 0}); break; }
      const U draw[] = {1, 1, 2, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12};
      U what = draw[r.below(17)], n = 0;
      if (unseen && what <= 8 && what != 3 && what != 4) what = 10, n = parity ^ 1, unseen = false;
      else if (what >= 9) n = r.below(2);
      const U much[] = {1, 2, 16, 1 + r.below(64), 1 + r.below(U(most)), U(abs(bytes)), U(abs(bytes)), 0};
      const U few[] = {1, 2, 3, U(missing), 0};
      if (what == 3 || what == 4 || what == 5 || what == 8) n = much[r.below(8)];
      if (what == 2 || what == 7) n = few[r.below(5)];
      const bool one = what == 1 || what == 5 || what == 6 || what == 8;
      const int arrivals = one ? 1 : what == 2 || what == 7 ? int(n) : 0, more = what == 3 || what == 5 || what == 8 ? int(n) : what == 4 ? -int(n) : 0;
      const bool drops = what >= 6 && what <= 8;
      if (arrivals > missing || abs(bytes + more) > most || (drops && expected - arrivals < 1)) { i--; continue; }
      if (what >= 9 && what <= 12 && what != 10) unseen = unseen && what != 12 ? unseen : unseen && n == parity;
      if (what == 10 && n != parity) unseen = false;
      bytes += more, missing -= arrivals, expected -= drops ? arrivals : 0;
      if ((arrivals || more) && !missing && !bytes) parity ^= 1, missing = expected, unseen = true;
      all.push_back({what, n});
    }
  }
  return all;
}

/* ---- copies between global memory and a block ---- */

constexpr U kPlace = 256;
struct Copy_ {
  U kind, bytes, x, y, to, from;
};
struct Got {
  Byte b[kPlace];
  U ended, pad[3];
};
__device__ inline U ended(U word, U parity) {
  U yes;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "r"(parity) : "memory");
  return yes;
}
__global__ void copies(const Copy_* all, const Byte* in, Byte* up, Got* out) {
  SHARED
  if (threadIdx.x) return;
  const Copy_ c = all[blockIdx.x];
  Byte* s = smem + 128;
  Got& to = out[blockIdx.x];
  const U word = at(smem) + 8, d = at(s) + c.to;
  const Byte* from = in + c.from;
  Byte* there = up + blockIdx.x * kPlace + c.from;
  const bool outward = c.kind >= 6;
  for (U i = 0; i < kPlace; i++) s[i] = outward || c.kind == 5 ? in[512 + i] : 0xC3;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(word) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  asm volatile("fence.proxy.async;" : : : "memory");
  L policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  if (!outward) asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;" : : "r"(word), "r"(c.bytes) : "memory");
  switch (c.kind) {
    case 0: asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" : : "r"(d), "l"(from), "r"(c.bytes), "r"(word) : "memory"); break;
    case 1: asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" : : "r"(d), "l"(from), "r"(c.bytes), "r"(word) : "memory"); break;
    case 2: asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob [%0], [%1], %2, %3, %4, [%5];" : : "r"(d), "l"(from), "r"(c.bytes), "r"(c.x), "r"(c.y), "r"(word) : "memory"); break;
    case 3: asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" : : "r"(d), "l"(from), "r"(c.bytes), "r"(word), "h"((uint16_t)c.x) : "memory"); break;
    case 4: asm volatile("cp.async.bulk.shared::cluster.global.L2::cache_hint.mbarrier::complete_tx::bytes [%0+16], [%1+32], %2, [%3], %4;" : : "r"(d), "l"(from), "r"(c.bytes), "r"(word), "l"(policy) : "memory"); break;
    case 5: asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" : : "r"(d), "r"(at(s) + c.from), "r"(c.bytes), "r"(word) : "memory"); break;
    case 6: asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" : : "l"(there), "r"(d), "r"(c.bytes) : "memory"); break;
    case 7: asm volatile("cp.async.bulk.global.shared::cta.bulk_group.cp_mask [%0], [%1], %2, %3;" : : "l"(there), "r"(d), "r"(c.bytes), "h"((uint16_t)c.x) : "memory"); break;
    case 8: asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;" : : "l"(there), "r"(d), "r"(c.bytes), "l"(policy) : "memory"); break;
  }
  if (outward) {
    // The source can change after wait_group.read, and not before.
    asm volatile("cp.async.bulk.commit_group;" : : : "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" : : : "memory");
    for (U i = 0; i < kPlace; i++) s[i] = 0x11;
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 16;" : : "l"(up + blockIdx.x * kPlace + kPlace - 16), "r"(at(s)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" : : : "memory");
    asm volatile("cp.async.bulk.wait_group 1;" : : : "memory");
    asm volatile("cp.async.bulk.wait_group.sync_restrict::proxy::async 0;" : : : "memory");
    to.ended = 1;
    return;
  }
  while (!ended(word, 0)) {}
  // A GB10 may have the ignored bytes of the source or not, so they are left out.
  const U skip = c.kind == 2 ? c.x : 0, tail = c.kind == 2 ? c.y : 0;
  for (U i = 0; i < kPlace; i++) to.b[i] = i - c.to < skip || c.to + c.bytes - 1 - i < tail ? 0 : s[i];
  to.ended = 1 + ended(word, 1);
}
std::vector<Copy_> cases() {
  std::vector<Copy_> all;
  const auto to = [&](U kind, U bytes, U x, U y, U t, U f) { all.push_back({kind, bytes, x, y, t, f}); };
  for (U k : {0, 1, 4, 6, 8})
    for (U n = 0; n <= 208; n += 16) to(k, n, 0, 0, 0, 0), to(k, n, 0, 0, 16, n < 160 ? 32 : 0);
  for (U n = 16; n <= 128; n += 16) to(3, n, 1, 0, 16, 48), to(5, n, 0, 0, 128, 128 - n);
  for (U n = 16; n <= 48; n += 16)
    for (U x = 0; x < 16; x++)
      for (U y = 0; y < 16; y++)
        if (x + y < n) to(2, n, x, y, 16, 32);
  Random r{77};
  for (U i = 0; i < 640; i++) {
    const U bytes = 16 * (1 + r.below(14));  // drawn first: the order of the arguments of a call is up to the compiler
    const U mask = i < 16 ? 1u << i : i == 16 ? 0 : i == 17 ? 65535 : r.below(65536);
    to(7, bytes, mask, 0, 0, 0);
  }
  return all;
}

/* ---- reductions into global memory ---- */

#define REDUCTIONS(X)                                                                                                                                                   \
  X(0, "add.u32", 4) X(1, "add.s32", 4) X(2, "add.u64", 8) X(3, "min.u32", 4) X(4, "max.u32", 4) X(5, "min.s32", 4) X(6, "max.s32", 4) X(7, "min.u64", 8) X(8, "max.u64", 8)  \
  X(9, "min.s64", 8) X(10, "max.s64", 8) X(11, "inc.u32", 4) X(12, "dec.u32", 4) X(13, "and.b32", 4) X(14, "or.b32", 4) X(15, "xor.b32", 4) X(16, "and.b64", 8)             \
  X(17, "or.b64", 8) X(18, "xor.b64", 8) X(19, "add.f32", 32) X(20, "add.noftz.f32", 32) X(21, "add.f64", 64) X(22, "add.noftz.f16", 16) X(23, "min.f16", 16)               \
  X(24, "max.f16", 16) X(25, "add.noftz.bf16", 17) X(26, "min.bf16", 17) X(27, "max.bf16", 17)
constexpr U kBytes = 4096;
__global__ void reductions(U op, Byte* a, const Byte* b) {
  SHARED
  for (U i = threadIdx.x * 8; i < kBytes; i += blockDim.x * 8) *(L*)(smem + i) = *(const L*)(b + blockIdx.x * kBytes + i);
  __syncthreads();
  if (threadIdx.x) return;
  asm volatile("fence.proxy.async;" : : : "memory");
  Byte* to = a + blockIdx.x * kBytes;
  switch (op) {
#define CASE(N, NAME, KIND) \
  case N: asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group." NAME " [%0], [%1], %2;" : : "l"(to), "r"(at(smem)), "r"(kBytes) : "memory"); break;
    REDUCTIONS(CASE)
  }
  asm volatile("cp.async.bulk.commit_group;" : : : "memory");
  asm volatile("cp.async.bulk.wait_group 0;" : : : "memory");
}
// Pairs of numbers: all special ones with each other, for 16 bits also with every number, and drawn ones whose exponents are close.
template <class T>
void pairs(std::vector<Byte>& a, std::vector<Byte>& b, int mantissa) {
  const int w = 8 * sizeof(T);
  const T sign = T(T(1) << (w - 1)), all = T(~T(0));
  Random r{L(w + mantissa)};
  std::vector<T> special;
  const auto give = [&](T x, T y) {
    a.insert(a.end(), (Byte*)&x, (Byte*)(&x + 1));
    b.insert(b.end(), (Byte*)&y, (Byte*)(&y + 1));
  };
  if (mantissa) {
    const T one = T(T(1) << mantissa), top = T(T(all & ~sign) >> mantissa << mantissa), quiet = T(one >> 1);
    for (T v : {T(0), T(1), T(2), T(one - 1), one, T(one + 1), T(top >> 1), T(top - 1), top, T(top + 1), T(top + quiet), T(top + quiet + 1), T(all & ~sign), T(top - one), T(3 * one), T(3 * one + 1)})
      special.push_back(v), special.push_back(T(v | sign));
  } else {
    for (T v : {T(0), T(1), T(2), T(5), T(sign - 1), sign, T(sign + 1), T(all - 1), all}) special.push_back(v);
  }
  for (T x : special)
    for (T y : special) give(x, y);
  if (w == 16)
    for (T x : special)
      for (U y = 0; y < 65536; y += 1 + (x > 2) * 6) give(x, T(y)), give(T(y), x);
  for (U i = 0; i < 40000; i++) {
    const T x = T(r.next() >> r.below(3) * 7 % w);
    T y = T(r.next());
    if (mantissa && r.below(4)) y = T((y & (sign | T((T(1) << mantissa) - 1))) | T(T(x & ~sign) >> mantissa) << mantissa), y = T(y + (T(r.below(5)) << mantissa));
    if (!mantissa && r.below(3) == 0) y = T(x + r.below(3) - 1);
    give(x, y);
  }
  while (a.size() % kBytes) a.push_back(0), b.push_back(0);
}

/* ---- four blocks of a cluster that write into each other ---- */

constexpr U kSize = 4, kLanes = 32, kRounds = 6, kShared = 4096, kWords = 1024, kGrid = 16;
constexpr U kFrom = 512, kNext = 1024, kAll = 1536, kSum = 2048, kSlots = 2560, kCount = 3584;
#define EACH(X) X(0, "add.u32") X(1, "add.s32") X(2, "min.u32") X(3, "max.u32") X(4, "min.s32") X(5, "max.s32") X(6, "inc.u32") X(7, "dec.u32") X(8, "and.b32") X(9, "or.b32") X(10, "xor.b32")
__global__ void cluster(const U* in, U* out, U op) {
  SHARED
  const U rank = __clusterRelativeBlockRank(), next = (rank + 1) % kSize, t = threadIdx.x, block = blockIdx.x;
  L* const words = (L*)smem;  // [0] what comes from outside, [1] the multicast, [2] the reductions, [3] one word of each lane, [4] "I am ready" of the next block
  const auto there = [](void* p, U r) { return at(__cluster_map_shared_rank(p, r)); };
  if (!t) {
    for (U i = 0; i < 5; i++) {
      const U n = i == 2 ? kSize : i == 3 ? kLanes : 1;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(at(words + i)), "r"(n) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  for (U i = t * 4; i < kShared; i += kLanes * 4)
    if (i >= 64) *(U*)(smem + i) = i < kFrom + 512 ? in[(block * 128 + i / 4 + op) % kWords] : op == 7 || op == 6 ? 5u : 0x01010101u * (i / 4 % 199);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  U sum = 0;
  for (U round = 0; round < kRounds; round++) {
    const U parity = round & 1, bytes = 16 + 48 * (round + 1);
    if (!t) {
      // To the next block: half from global memory and half from here. The next block does not know how much, so this one tells its barrier.
      asm volatile("mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%0], %1;" : : "r"(there(words, next)), "r"(bytes + 64) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   : : "r"(there(smem + kNext, next)), "l"(in + (block * 64 + round * 4) % 512), "r"(bytes), "r"(there(words, next)) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];"
                   : : "r"(there(smem + kNext + 384, next)), "r"(at(smem + kFrom + 16 * round)), "r"(there(words, next)) : "memory");
      // One block to those of a mask. Each expects its own.
      const U root = round % kSize, mask = round == 0 ? 15u : round * 7 % 15 + 1;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" : : "r"(at(words + 1)), "r"(mask >> rank & 1 ? 128 : 0) : "memory");
      if (rank == root)
        asm volatile("cp.async.bulk.shared::cluster.global.multicast::cluster.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2], %3;"
                     : : "r"(at(smem + kAll)), "l"(in + 512 + 32 * round), "r"(at(words + 1)), "h"((uint16_t)mask) : "memory");
      // All blocks into the memory of one.
      const U to = there(smem + kSum, root), word = there(words + 2, root), from = at(smem + kFrom);
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], 256;" : : "r"(word) : "memory");
      switch (op) {
#define ONE(N, NAME) \
  case N: asm volatile("cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes." NAME " [%0], [%1], 256, [%2];" : : "r"(to), "r"(op == 6 || op == 7 ? at(smem + kAll + 192) : from), "r"(word) : "memory"); break;
        EACH(ONE)
      }
    }
    // Each lane a store and a reduction from its registers.
    const U mail = there(smem + kSlots + 32 * t, next), counter = there(smem + kCount + 8 * (t % 8), next), word = there(words + 3, next), v = in[(block * 32 + t + round) % kWords];
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;" : : "r"(word), "r"((round % 5 == 0 ? 4 : round % 5 <= 2 ? 8 : 16) + 4) : "memory");
    switch (round % 5) {
      case 0: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" : : "r"(mail), "r"(v), "r"(word) : "memory"); break;
      case 1: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];" : : "r"(mail), "l"((L)v << 32 | t), "r"(word) : "memory"); break;
      case 2: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" : : "r"(mail), "r"(v), "r"(t), "r"(word) : "memory"); break;
      case 3: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b64 [%0], {%1, %2}, [%3];" : : "r"(mail), "l"((L)v), "l"((L)t << 40), "r"(word) : "memory"); break;
      case 4: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(mail), "r"(v), "r"(t), "r"(~v), "r"(round), "r"(word) : "memory"); break;
    }
    const U one = op == 6 || op == 7 ? 9 : v;
    switch (op) {
#define SINGLE(N, NAME) \
  case N: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes." NAME " [%0], %1, [%2];" : : "r"(counter), "r"(one), "r"(word) : "memory"); break;
      EACH(SINGLE)
    }
    while (!ended(at(words), parity)) {}
    while (!ended(at(words + 1), parity)) {}
    while (!ended(at(words + 3), parity)) {}
    if (rank == round % kSize)
      while (!ended(at(words + 2), (round / kSize) & 1)) {}
    // The registers see all of it. The next round starts when every block has.
    for (U i = t * 4 + kNext; i < kShared; i += kLanes * 4)
      if (i < kSum || i >= kSum + 512 || rank == round % kSize) sum = sum * 0x01000193u + *(volatile U*)(smem + i);
    out[block * kLanes * (kRounds + 1) + round * kLanes + t] = sum;
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
  }
  // Then the memory goes out in two groups.
  if (!t) {
    asm volatile("fence.proxy.async;" : : : "memory");
    U* const last = out + kGrid * kLanes * (kRounds + 1) + block * (kShared - 512) / 4;
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 1536;" : : "l"(last), "r"(at(smem + 512)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" : : : "memory");
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;" : : "l"(last + 384), "r"(at(smem + 2048)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" : : : "memory");
    asm volatile("cp.async.bulk.wait_group 1;" : : : "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" : : : "memory");
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

/* ---- launches ---- */

#ifdef __CUDACC__
void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(1);
}
template <class T>
struct Gpu {
  T* p;
  size_t n;
  explicit Gpu(size_t n_) : n(n_) { ok(cudaMalloc(&p, n * sizeof(T))), ok(cudaMemset(p, 0xC3, n * sizeof(T))); }
  explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) { ok(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> back() { std::vector<T> v(n); ok(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
template <class... P, class... A>
void launch(U blocks, U threads, U clusters, size_t bytes, void (*kernel)(P...), A... args) {
  cudaLaunchConfig_t c = {};
  cudaLaunchAttribute a = {};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = clusters, a.val.clusterDim.y = a.val.clusterDim.z = 1;
  c.gridDim = blocks, c.blockDim = threads, c.dynamicSmemBytes = bytes, c.attrs = &a, c.numAttrs = 1;
  ok(cudaLaunchKernelEx(&c, kernel, P(args)...)), ok(cudaDeviceSynchronize());
}
#else
template <class T>
struct Gpu {
  std::vector<T> v;
  T* p;
  size_t n;
  static T* aligned(std::vector<T>& v, size_t n) { v.resize(n + 128 / sizeof(T) + 1); uintptr_t a = (uintptr_t)v.data(); return (T*)((a + 127) / 128 * 128); }
  explicit Gpu(size_t n_) : p(aligned(v, n_)), n(n_) { memset((void*)p, 0xC3, n * sizeof(T)); }
  explicit Gpu(const std::vector<T>& from) : Gpu(from.size()) { memcpy((void*)p, from.data(), n * sizeof(T)); }
  std::vector<T> back() { return std::vector<T>(p, p + n); }
};
template <class... P, class... A>
void launch(U blocks, U threads, U clusters, size_t bytes, void (*kernel)(P...), A... args) {
  const auto ready = [] {
    alignas(128) static thread_local unsigned char region[1 << 14];
    emu::shared_region(region, sizeof region);
  };
  ready();
  emu::blocks_together(clusters > 1 ? 2 * clusters : 1, ready, 1u << 18);
  emu::run_grid(dim3(blocks), dim3(threads), dim3(clusters), bytes, [&] { kernel(P(args)...); });
}
#endif

template <class T>
void save(FILE* f, const std::vector<T>& v) {
  if (fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) exit(5);
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  FILE* f = fopen(argv[2], "wb");
  if (!f) return 3;
  const char* part = argv[1];
  if (!strcmp(part, "states")) {
    Gpu<Step> in(programs());
    Gpu<Seen> out(kSteps * kPrograms);
    launch(kPrograms, 32, 1, 64, states, in.p, out.p);
    save(f, out.back());
  } else if (!strcmp(part, "copies")) {
    const std::vector<Copy_> all = cases();
    std::vector<Byte> bytes(1024);
    for (U i = 0; i < 1024; i++) bytes[i] = Byte(i * 7 + (i >> 8) * 31 + 1);
    Gpu<Copy_> in(all);
    Gpu<Byte> from(bytes), up(all.size() * kPlace);
    Gpu<Got> out(all.size());
    launch(U(all.size()), 32, 1, 512, copies, in.p, from.p, up.p, out.p);
    save(f, out.back()), save(f, up.back());
  } else if (!strcmp(part, "reductions")) {
#define KIND(N, NAME, K) K,
    const U kinds[] = {REDUCTIONS(KIND)};
    for (U op = 0; op < sizeof kinds / sizeof *kinds; op++) {
      std::vector<Byte> a, b;
      if (kinds[op] == 4) pairs<uint32_t>(a, b, 0);
      if (kinds[op] == 8) pairs<uint64_t>(a, b, 0);
      if (kinds[op] == 16) pairs<uint16_t>(a, b, 10);
      if (kinds[op] == 17) pairs<uint16_t>(a, b, 7);
      if (kinds[op] == 32) pairs<uint32_t>(a, b, 23);
      if (kinds[op] == 64) pairs<uint64_t>(a, b, 52);
      Gpu<Byte> to(a), from(b);
      launch(U(a.size() / kBytes), 32, 1, kBytes, reductions, op, to.p, from.p);
      save(f, to.back());
    }
  } else if (!strcmp(part, "cluster")) {
    std::vector<U> values(kWords);
    Random r{5};
    for (U& v : values) v = U(r.next());
    Gpu<U> in(values);
    for (U op = 0; op < 11; op++) {
      Gpu<U> out(kGrid * kLanes * (kRounds + 1) + kGrid * (kShared - 512) / 4);
      launch(kGrid, kLanes, kSize, kShared, cluster, in.p, out.p, op);
      save(f, out.back());
    }
  } else return 4;
  return fclose(f) ? 5 : 0;
}
