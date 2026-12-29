// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif
using U = uint32_t;
using L = unsigned long long;
constexpr U width = 128, groups = 4;
struct Record { U flags[5], rank[3], near[3], far[3], equal[4], payload[2]; };
static_assert(sizeof(Record) == 80);
extern __shared__ __align__(128) U data[];

__global__ void sweep(Record* out, const U* in) {
  const U thread = threadIdx.x, id = blockIdx.x * width + thread;
  const U here = __clusterRelativeBlockRank(), count = __clusterSizeInBlocks();
  data[thread] = in[id];
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  for (U turn = 0; turn < count; ++turn) {
    const U dest = (here + turn + thread) % count;
    const U at = (17 * thread + 7 * turn + 3 * here) % width;
    Record* r = out + id * count + turn;
    const U* src = data + at;
    const U* native = static_cast<const U*>(__cluster_map_shared_rank(src, dest));
#ifdef NATIVE
    const U* p = native;
    const U* q = static_cast<const U*>(__cluster_map_shared_rank(p, here));
    r->flags[0] = __isShared(p);
    r->flags[1] = __isCtaShared(p);
    r->flags[2] = __isClusterShared(p);
    r->flags[3] = __isGlobal(p);
    r->flags[4] = __isLocal(p);
    r->rank[0] = __cluster_query_shared_rank(p);
    r->rank[1] = r->rank[0];
    r->rank[2] = r->rank[0];
    r->near[0] = U(__cvta_generic_to_shared(src));
    r->near[1] = __cluster_map_shared_multicast(src, 1u).x;
    r->near[2] = r->near[1];
    r->far[0] = __cluster_map_shared_multicast(p, 1u).x;
    r->far[1] = r->far[0];
    r->far[2] = r->far[0];
    r->equal[0] = src == q;
    r->equal[1] = p == native;
    r->equal[2] = src == __cvta_shared_to_generic(r->near[0]);
    r->equal[3] = src == p;
    r->payload[0] = *p;
    r->payload[1] = *q;
#else
    L p, q, mine, local, cluster, other, mapped, back, here64;
    U mapped32;
    asm volatile("cvta.to.shared.u64 %0,%1;" : "=l"(mine) : "l"(src));
    asm volatile("cvta.to.shared::cta.u64 %0,%1;" : "=l"(local) : "l"(src));
    asm volatile("cvta.to.shared::cluster.u64 %0,%1;" : "=l"(cluster) : "l"(src));
    asm volatile("mapa.u64 %0,%1,%2;" : "=l"(p) : "l"(src), "r"(dest));
    asm volatile("mapa.u64 %0,%1,%2;" : "=l"(q) : "l"(p), "r"(here));
    asm volatile("cvta.to.shared::cluster.u64 %0,%1;" : "=l"(other) : "l"(p));
    asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(mapped32) : "r"(U(cluster)), "r"(dest));
    asm volatile("mapa.shared::cluster.u64 %0,%1,%2;" : "=l"(mapped) : "l"(cluster), "r"(dest));
    asm volatile("cvta.shared::cluster.u64 %0,%1;" : "=l"(back) : "l"(mapped));
    asm volatile("cvta.shared::cta.u64 %0,%1;" : "=l"(here64) : "l"(local));
#define CHECK(index, space) \
    asm volatile("{ .reg .pred p; isspacep." space " p,%1; selp.u32 %0,1,0,p; }" : "=r"(r->flags[index]) : "l"(p))
    CHECK(0, "shared");
    CHECK(1, "shared::cta");
    CHECK(2, "shared::cluster");
    CHECK(3, "global");
    CHECK(4, "local");
#undef CHECK
    asm volatile("getctarank.u64 %0,%1;" : "=r"(r->rank[0]) : "l"(p));
    asm volatile("getctarank.shared::cluster.u64 %0,%1;" : "=r"(r->rank[1]) : "l"(mapped));
    asm volatile("getctarank.shared::cluster.u32 %0,%1;" : "=r"(r->rank[2]) : "r"(mapped32));
    r->near[0] = U(mine);
    r->near[1] = U(local);
    r->near[2] = U(cluster);
    r->far[0] = U(other);
    r->far[1] = mapped32;
    r->far[2] = U(mapped);
    r->equal[0] = src == reinterpret_cast<const U*>(q);
    r->equal[1] = reinterpret_cast<const U*>(p) == native && back == p;
    r->equal[2] = src == reinterpret_cast<const U*>(here64) && mine == U(mine) && local == U(local)
                  && cluster == U(cluster) && other == U(other) && mapped == U(mapped);
    r->equal[3] = src == reinterpret_cast<const U*>(p);
    r->payload[0] = *reinterpret_cast<const U*>(back);
    r->payload[1] = *reinterpret_cast<const U*>(q);
#endif
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#else
alignas(128) thread_local U data[width + 1024];
#endif

int main() {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
#else
  auto init = [] { emu::shared_region(data, sizeof data); };
  init();
  emu::blocks_together(8, init);
#endif
  FILE* f = fopen("mapping.in", "wb");
  FILE* g = fopen("mapping.out", "wb");
  if (!(f && g)) return 3;
  U seed = 0x5408487;
  for (U count : {1u, 2u, 3u, 4u, 5u, 8u}) {
    const U blocks = groups * count;
    std::vector<U> in(blocks * width);
    std::vector<Record> out(in.size() * count);
    for (U& word : in) {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      word = seed;
    }
    const size_t a = in.size() * sizeof(U), b = out.size() * sizeof(Record);
#ifdef __CUDACC__
    U* src;
    Record* dst;
    check(cudaMalloc(&src, a));
    check(cudaMalloc(&dst, b));
    check(cudaMemcpy(src, in.data(), a, cudaMemcpyHostToDevice));
    cudaLaunchAttribute at{};
    at.id = cudaLaunchAttributeClusterDimension;
    at.val.clusterDim.x = count;
    at.val.clusterDim.y = at.val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = blocks;
    cfg.blockDim = width;
    cfg.dynamicSmemBytes = width * sizeof(U);
    cfg.attrs = &at;
    cfg.numAttrs = 1;
    check(cudaLaunchKernelEx(&cfg, sweep, dst, static_cast<const U*>(src)));
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(), dst, b, cudaMemcpyDeviceToHost));
    check(cudaFree(src));
    check(cudaFree(dst));
#else
    emu::run_grid(blocks, width, count, width * sizeof(U), [&] { sweep(out.data(), in.data()); });
#endif
    if (fwrite(in.data(), 1, a, f) != a || fwrite(out.data(), 1, b, g) != b) return 3;
  }
  return fclose(f) || fclose(g);
}
