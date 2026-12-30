// SPDX-License-Identifier: Apache-2.0
// The simple statements of <cuda/ptx> without that header: loads and stores of global memory with every word about caches, barriers of a cluster, fences, elect.sync and what a lane reads of itself.
// The same source runs on a GB10 with nvcc and through tools/inline_ptx.py. plain OUT
#include "../ptx_bulk/common.h"

constexpr U kPlace = 64;  // bytes of each access
#define KEEPS(X, HEAD, MORE)                                                                                        \
  X(HEAD MORE, , ) X(HEAD ".L1::evict_first" MORE, , ) X(HEAD ".L1::evict_last" MORE, , ) X(HEAD ".L1::no_allocate" MORE, , ) \
  X(HEAD ".L2::cache_hint" MORE, ", %5", policy) X(HEAD ".L1::evict_first.L2::cache_hint" MORE, ", %5", policy)     \
  X(HEAD ".L1::evict_last.L2::cache_hint" MORE, ", %5", policy) X(HEAD ".L1::no_allocate.L2::cache_hint" MORE, ", %5", policy)

#define LOAD(NAME, HINT, P)                                                                                                                                         \
  {                                                                                                                                                                 \
    const L at = (L)(in + kPlace * (n * 8 + blockIdx.x * 5)), policy = kept;                                                                                        \
    U r = 0;                                                                                                                                                        \
    uint16_t h = 0;                                                                                                                                                 \
    L l = 0, q[4] = {};                                                                                                                                             \
    asm volatile(NAME ".b8 %0, [%1]" HINT ";" : "=r"(r) : "l"(at + 3), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory"); keep(r);                                     \
    asm volatile(NAME ".b16 %0, [%1]" HINT ";" : "=h"(h) : "l"(at + 6), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory"); keep(h);                                    \
    asm volatile(NAME ".b32 %0, [%1]" HINT ";" : "=r"(r) : "l"(at + 12), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory"); keep(r);                                   \
    asm volatile(NAME ".b64 %0, [%1]" HINT ";" : "=l"(l) : "l"(at + 24), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory"); keep(l);                                   \
    asm volatile("{ .reg .b128 w; " NAME ".b128 w, [%2]" HINT "; mov.b128 {%0, %1}, w; }" : "=l"(q[0]), "=l"(q[1]) : "l"(at + 48), "r"(0), "r"(0), "l"(policy) : "memory"); keep(q[0]), keep(q[1]); \
    asm volatile(NAME ".v4.b64 {%0, %1, %2, %3}, [%4]" HINT ";" : "=l"(q[0]), "=l"(q[1]), "=l"(q[2]), "=l"(q[3]) : "l"(at + 32), "l"(policy) : "memory"); keep(q[0]), keep(q[1]), keep(q[2]), keep(q[3]); \
    n++;                                                                                                                                                            \
  }
#define STORE(NAME, HINT, P)                                                                                                                                        \
  {                                                                                                                                                                 \
    const L at = (L)(to + 2 * kPlace * n++), policy = kept, v = r.next();                                                                                            \
    asm volatile(NAME ".b8 [%0], %1" HINT ";" : : "l"(at + 3), "r"((U)v), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory");                                           \
    asm volatile(NAME ".b16 [%0], %1" HINT ";" : : "l"(at + 6), "h"((uint16_t)(v >> 9)), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory");                            \
    asm volatile(NAME ".b32 [%0], %1" HINT ";" : : "l"(at + 12), "r"((U)(v >> 5)), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory");                                  \
    asm volatile(NAME ".b64 [%0], %1" HINT ";" : : "l"(at + 24), "l"(~v), "r"(0), "r"(0), "r"(0), "l"(policy) : "memory");                                           \
    asm volatile("{ .reg .b128 w; mov.b128 w, {%1, %2}; " NAME ".b128 [%0], w" HINT "; }" : : "l"(at + 48), "l"(v * 3), "l"(v * 5), "r"(0), "r"(0), "l"(policy) : "memory"); \
    asm volatile(NAME ".v4.b64 [%0], {%1, %2, %3, %4}" HINT ";" : : "l"(at + 64), "l"(v), "l"(v * 7), "l"(v * 9), "l"(v * 11), "l"(policy) : "memory");              \
  }

__global__ void memory(const Byte* in, L* out, Byte* stored) {
  if (threadIdx.x) return;
  L kept;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(kept));
  U n = 0, m = 0;
  const auto keep = [&](L v) { out[blockIdx.x * 1024 + m++] = v; };
  KEEPS(LOAD, "ld.global", "")
  KEEPS(LOAD, "ld.global", ".L2::256B")
  Byte* const to = stored + blockIdx.x * 4096;
  Random r{blockIdx.x};
  n = 0;
  KEEPS(STORE, "st.global", "")
  asm volatile("prefetch.global.L1 [%0]; prefetch.global.L2 [%0]; prefetch.global.L1::32B.valid_addr [%0]; prefetch.global.L2::evict_last [%0]; prefetch.global.L2::evict_normal [%0];" : : "l"(in) : "memory");
}

#define SPECIAL(NAME) asm volatile("mov.u32 %0, %%" NAME ";" : "=r"(v)); keep(v);
__global__ void lanes(U* out) {
  SHARED
  U n = 0, v, w, yes;
  L clock, later;
  const auto keep = [&](U x) { out[(blockIdx.x * blockDim.x + threadIdx.x) * 40 + n++] = x; };
  SPECIAL("clusterid.x") SPECIAL("clusterid.y") SPECIAL("clusterid.z") SPECIAL("nclusterid.x") SPECIAL("nclusterid.y") SPECIAL("nclusterid.z")
  SPECIAL("cluster_ctaid.x") SPECIAL("cluster_ctaid.y") SPECIAL("cluster_ctaid.z") SPECIAL("cluster_nctaid.x") SPECIAL("cluster_nctaid.y") SPECIAL("cluster_nctaid.z")
  SPECIAL("cluster_ctarank") SPECIAL("cluster_nctarank") SPECIAL("nwarpid") SPECIAL("dynamic_smem_size")
  asm volatile("{ .reg .pred p; mov.pred p, %%is_explicit_cluster; selp.b32 %0, 1, 0, p; }" : "=r"(yes)); keep(yes);
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(clock));
  asm volatile("mov.u32 %0, %%clock; mov.u32 %1, %%clock_hi;" : "=r"(v), "=r"(w));
  for (const U mask : {~0u, 0xFFFFFFF0u, 0xF0F0F000u, 0x80000001u}) {
    yes = 2;
    if (mask >> threadIdx.x % 32 & 1) asm volatile("{ .reg .pred p; elect.sync _|p, %1; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : "r"(mask));
    keep(yes);
  }
  // Each block writes, and then its neighbor reads: in turns by the barrier of the cluster.
  U rank, size;
  asm volatile("mov.u32 %0, %%cluster_ctarank; mov.u32 %1, %%cluster_nctarank;" : "=r"(rank), "=r"(size));
  U* const mine = (U*)smem + threadIdx.x;
  U* const other = (U*)__cluster_map_shared_rank(mine, (rank + 1) % size);
  *mine = 0;
#define TURN(ARRIVE, WAIT, FENCE)                             \
  *(volatile U*)mine = *mine * 5 + rank + threadIdx.x;        \
  asm volatile(FENCE ";" : : : "memory");                     \
  asm volatile(ARRIVE ";" : : : "memory");                    \
  asm volatile(WAIT ";" : : : "memory");                      \
  keep(*(volatile U*)other);                                  \
  asm volatile("barrier.cluster.arrive;" : : : "memory");     \
  asm volatile("barrier.cluster.wait;" : : : "memory");
  TURN("barrier.cluster.arrive", "barrier.cluster.wait", "fence.sc.cta")
  TURN("barrier.cluster.arrive.release", "barrier.cluster.wait.acquire", "fence.acq_rel.cluster")
  TURN("fence.release.cluster; barrier.cluster.arrive.relaxed", "barrier.cluster.wait; fence.acquire.cluster", "fence.sc.gpu")
  TURN("barrier.cluster.arrive", "barrier.cluster.wait", "fence.release.sync_restrict::shared::cta.cluster; fence.acquire.sync_restrict::shared::cluster.cluster; fence.sc.sys; fence.sc.cluster; fence.acq_rel.cta; fence.acq_rel.gpu; "
       "fence.acq_rel.sys; fence.acquire.cta; fence.acquire.gpu; fence.acquire.sys; fence.release.cta; fence.release.gpu; fence.release.sys; fence.alias.sync_restrict::read.release.sys")
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(later));
  keep(later > clock);
}

// Arrivals that do not end a phase, with their state in C++, and the layout.
__global__ void barriers(U* out) {
  SHARED
  if (threadIdx.x) return;
  const U word = at(smem), all = 5 + blockIdx.x * 7;
  U n = blockIdx.x * 16, left, yes;
  L state;
  const auto keep = [&](U x) { out[n++] = x; };
  asm volatile("mbarrier.init.layout::v0.shared.b64 [%0], %1;" : : "r"(word), "r"(all) : "memory");
  asm volatile("mbarrier.arrive.noComplete.shared.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(1 + blockIdx.x) : "memory");
  asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(left) : "l"(state)); keep(left);
  asm volatile("mbarrier.arrive_drop.noComplete.release.cta.shared::cta.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(2) : "memory");
  asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(left) : "l"(state)); keep(left);
  asm volatile("mbarrier.arrive.noComplete.release.cta.shared::cta.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(1) : "memory");
  asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(left) : "l"(state)); keep(left);
  asm volatile("{ .reg .pred p; mbarrier.test_wait.shared.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "l"(state) : "memory"); keep(yes);
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1], %2;" : "=l"(state) : "r"(word), "r"(left - 1) : "memory");
  asm volatile("{ .reg .pred p; mbarrier.test_wait.shared.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "l"(state) : "memory"); keep(yes);
  asm volatile("mbarrier.arrive.noComplete.shared.b64 %0, [%1], 1;" : "=l"(state) : "r"(word) : "memory");
  asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(left) : "l"(state)); keep(left);  // two less: they dropped out
  asm volatile("{ .reg .pred p; mbarrier.check_layout.layout::v0.shared::cta.b64 p, [%1]; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word) : "memory"); keep(yes);
  asm volatile("{ .reg .pred p; mbarrier.check_layout.layout::v1.shared::cta.b64 p, [%1]; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word) : "memory"); keep(yes);
}

// Lanes that end in the middle, also out of a function that a function calls.
__device__ U deeper(U* out, U depth) {
  if (depth == threadIdx.x % 11) {
    out[threadIdx.x] += 1000;
    asm volatile("exit;" : : : "memory");
  }
  return depth > 6 ? depth : deeper(out, depth + 1) + 1;
}
__global__ void leave(U* out) {
  out += blockIdx.x * 64;
  out[threadIdx.x] = blockIdx.x;
  if (threadIdx.x % 3 == blockIdx.x % 3) asm volatile("exit;" : : : "memory");
  out[threadIdx.x] += 100;
  const U d = deeper(out, 0);
  out[threadIdx.x] += 10000 * d;
}

int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "wb") : nullptr;
  if (!f) return 2;
  std::vector<Byte> bytes(65536);
  Random r{7};
  for (Byte& b : bytes) b = Byte(r.next() >> 11);
  constexpr U kMany = 64;
  Gpu<Byte> in(bytes), stored(kMany * 4096);
  Gpu<L> out(kMany * 1024);
  launch(kMany, 32, 1, 64, memory, in.p, out.p, stored.p);
  save(f, out.back()), save(f, stored.back());
  for (const U size : {1, 2, 4}) {
    Gpu<U> seen(8 * 64 * 40);
    launch(8, 64, size, 1024, lanes, seen.p);
    save(f, seen.back());
  }
  Gpu<U> counted(32 * 16);
  launch(32, 32, 1, 64, barriers, counted.p);
  save(f, counted.back());
  Gpu<U> left(64 * 64);
  launch(64, 64, 1, 64, leave, left.p);
  save(f, left.back());
  return fclose(f) ? 5 : 0;
}
