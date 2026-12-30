// SPDX-License-Identifier: Apache-2.0
// clusterlaunchcontrol: clusters that take the work of others, which then never start. Who takes what is open, so what is written is the same in every order.
// The same source runs on a GB10 with nvcc and through tools/inline_ptx.py. clusters OUT
#ifndef __CUDACC__
#define CUDA_EMU_ATOMICS
#endif
#include "../ptx_bulk/common.h"

__device__ inline U work(U cluster) { return cluster * 2654435761u ^ cluster >> 3; }

// Each cluster does its own part of the work, and then that of others as long as there is one that has not started.
__global__ void queue(U* done, U* blocks) {
  SHARED
  U rank, size;
  asm volatile("mov.u32 %0, %%cluster_ctarank; mov.u32 %1, %%cluster_nctarank;" : "=r"(rank), "=r"(size));
  const U word = at(smem), answer = at(smem + 16);
  if (!threadIdx.x) {
    atomicAdd(blocks, 1u);
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" : : "r"(word) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  asm volatile("barrier.cluster.arrive;" : : : "memory");
  asm volatile("barrier.cluster.wait;" : : : "memory");
  U x = blockIdx.x - rank, y = blockIdx.y, z = blockIdx.z;
  for (U round = 0;; round++) {
    // One lane of each block has a part of each
    if (threadIdx.x % 8 == round % 8) atomicAdd(done + (x + rank + gridDim.x * (y + gridDim.y * z)), work(x + 7 * y + 31 * z) + threadIdx.x / 8);
    if (!threadIdx.x) {
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], 16;" : : "r"(word) : "memory");
      if (size == 1) asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" : : "r"(answer), "r"(word) : "memory");
      else {
        // All blocks of the cluster hear the same. They must be there before the answer comes.
        asm volatile("barrier.cluster.arrive;" : : : "memory");
        asm volatile("barrier.cluster.wait;" : : : "memory");
        if (rank == size - 1) asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%0], [%1];" : : "r"(answer), "r"(word) : "memory");
      }
    } else if (size > 1) {
      asm volatile("barrier.cluster.arrive;" : : : "memory");
      asm volatile("barrier.cluster.wait;" : : : "memory");
    }
    for (U yes = 0; !yes;) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word), "r"(round & 1) : "memory");
    const L a = *(volatile L*)(smem + 16), b = *(volatile L*)(smem + 24);
    U yes, none;
    asm volatile("{ .reg .pred p; .reg .b128 r; mov.b128 r, {%1, %2}; clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r; selp.b32 %0, 1, 0, p; }" : "=r"(yes) : "l"(a), "l"(b));
    asm volatile("{ .reg .b128 r; mov.b128 r, {%4, %5}; clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, %3}, r; }" : "=r"(x), "=r"(y), "=r"(z), "=r"(none) : "l"(a), "l"(b));
    __syncthreads();
    if (!yes) break;
  }
}

__global__ void queries(const L* in, U* out) {
  const U i = threadIdx.x + 32 * blockIdx.x;
  const L a = in[2 * i], b = in[2 * i + 1];
  U* const o = out + 8 * i;
  asm volatile("{ .reg .pred p; .reg .b128 r; mov.b128 r, {%1, %2}; clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r; selp.b32 %0, 1, 0, p; }" : "=r"(o[0]) : "l"(a), "l"(b));
  asm volatile("{ .reg .b128 r; mov.b128 r, {%4, %5}; clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, %3}, r; }" : "=r"(o[1]), "=r"(o[2]), "=r"(o[3]), "=r"(o[4]) : "l"(a), "l"(b));
  asm volatile("{ .reg .b128 r; mov.b128 r, {%1, %2}; clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, r; }" : "=r"(o[5]) : "l"(a), "l"(b));
  asm volatile("{ .reg .b128 r; mov.b128 r, {%1, %2}; clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, r; }" : "=r"(o[6]) : "l"(a), "l"(b));
  asm volatile("{ .reg .b128 r; mov.b128 r, {%1, %2}; clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, r; }" : "=r"(o[7]) : "l"(a), "l"(b));
}

int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "wb") : nullptr;
  if (!f) return 2;
  const struct {
    dim3 grid;
    U size;
  } all[] = {{dim3(400), 1}, {dim3(40, 9), 1}, {dim3(12, 5, 7), 1}, {dim3(300), 2}, {dim3(24, 6, 5), 4}};
  for (const auto& c : all) {
    const U n = c.grid.x * c.grid.y * c.grid.z;
    Gpu<U> done(std::vector<U>(n, 0)), blocks(std::vector<U>(1, 0));
    launch(c.grid, 32, c.size, 64, queue, done.p, blocks.p);
    save(f, done.back());
    const U ran = blocks.back()[0];
    if (!ran || ran > n || ran % c.size) return 7;
    printf("%u of %u blocks ran\n", ran, n);
  }
  std::vector<L> in(2 * 65536);
  Random r{5};
  for (size_t i = 0; i < in.size(); i++) in[i] = i % 2 && i % 8 < 5 ? 1ull << i / 8 % 64 : r.next();
  Gpu<L> from(in);
  Gpu<U> to(8 * 65536);
  launch(2048, 32, 1, 64, queries, from.p, to.p);
  save(f, to.back());
  return fclose(f) ? 5 : 0;
}
