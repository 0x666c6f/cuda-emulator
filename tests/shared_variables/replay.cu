// SPDX-License-Identifier: Apache-2.0
// Copies, barriers and rows of matrices in `__shared__` variables with a size of their own: the same source for nvcc on a GB10 and for the emulator. replay PART FILE writes the output.
#include "../ptx_bulk/common.h"
#include <iostream>  // with an asm statement of the C++ library, which is not PTX
#include <string>
#define KERNEL __global__ void
#define VARIABLES __shared__ __align__(128) Byte box[8192]; __shared__ L word;

__device__ void prepare(L* word, U arrivals) {
  if (!threadIdx.x) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(at(word)), "r"(arrivals) : "memory");
  __syncthreads();
}
__device__ void meet(L* word, U parity) {
  for (U yes = 0; !yes;) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(at(word)), "r"(parity) : "memory");
}

// cp.async of 4, 8 and 16 bytes, and of fewer with zeros behind them, some also by a barrier. An address of 64 bits counts with its lower half
KERNEL copies(const Byte* in, Byte* out) {
  VARIABLES
  prepare(&word, blockDim.x);
  const U t = threadIdx.x;
  for (U round = 0; round < 12; round++) {
    Random r{(L(blockIdx.x) << 32) + round * 1000u + t};
    Byte* const to = box + 16 * ((t * 5 + round * 7) % 512);
    const Byte* const from = in + 16 * r.below(4096);
    const U kind = (t + round) % 5;
    if (kind == 0) { for (int i = 0; i < 4; i++) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(at(to + 4 * i)), "l"(from + 4 * (3 - i)) : "memory"); }
    if (kind == 1) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" : : "r"(at(to)), "l"(from + 8) : "memory"); asm volatile("cp.async.ca.shared.global [%0+8], [%1+16], 8;" : : "r"(at(to)), "l"(from - 16) : "memory"); }
    if (kind == 2) asm volatile("cp.async.cg.shared.global [%0], [%1], %2;" : : "r"(at(to)), "l"(from), "n"(16) : "memory");
    if (kind == 3) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(at(to)), "l"(from), "r"(4 * r.below(5)) : "memory");
    if (kind == 4) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" : : "l"((L)t << 40 | at(to)), "l"(from) : "memory");
    if (round % 2) {
      asm volatile("cp.async.mbarrier.arrive.shared.b64 [%0];" : : "r"(at(&word)) : "memory");
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 1;" : : "r"(at(&word)) : "memory");
      meet(&word, round / 2 % 2);
    } else {
      asm volatile("cp.async.commit_group;" : : : "memory"); asm volatile("cp.async.wait_group 0;" : : : "memory"); __syncthreads();
    }
    const U peer = (t + 1) % blockDim.x;  // what another thread has brought
    for (U i = 0; i < 4; i++) ((U*)out)[4 * ((blockIdx.x * 12 + round) * blockDim.x + t) + i] = ((U*)box)[4 * ((peer * 5 + round * 7) % 512) + i];
    __syncthreads();
  }
}
// Bulk copies into a variable, a change of what they brought, and bulk copies out of it. Dynamic shared memory is there too, and one of the copies goes there
KERNEL bulk(const Byte* in, Byte* out) {
  SHARED
  VARIABLES
  prepare(&word, 1);
  const U t = threadIdx.x;
  for (U round = 0; round < 8; round++) {
    Random r{(L(blockIdx.x) << 32) + round};
    const U bytes = 16 * (1 + r.below(255)), first = 128 * r.below(8), from = 16 * r.below(3800);
    if (!t) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" : : "r"(at(&word)), "r"(bytes + 1024) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" : : "r"(at(box + first)), "l"(in + from), "r"(bytes), "r"(at(&word)) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];" : : "r"(at(smem)), "l"(in + from + 16), "r"(at(&word)) : "memory");
    }
    meet(&word, round % 2);
    U sum = 0;
    for (U i = t; i < bytes / 4; i += blockDim.x) sum = sum * 31 + ((U*)(box + first))[i];
    if (t < 256) sum += ((U*)smem)[t];
    ((U*)(box + 5120))[t] = sum;
    __syncthreads();
    if (t == 5) {
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 512;" : : "l"(out + 512 * (blockIdx.x * 8 + round)), "r"(at(box + 5120)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" : : : "memory"); asm volatile("cp.async.bulk.wait_group 0;" : : : "memory");
    }
    __syncthreads();
  }
}
// ldmatrix of one, two and four rows of eight threads, and st.bulk before it
KERNEL rows(const Byte* in, Byte* out) {
  VARIABLES
  word = 0;
  const U t = threadIdx.x, lane = t % 32;
  for (U i = t; i < 2048; i += blockDim.x) ((U*)box)[i] = ((const U*)in)[(i + 512 * blockIdx.x) % 16384];
  __syncthreads();
  if (!t) asm volatile("st.bulk.shared::cta [%0], %1, 0;" : : "r"(at(box + 1024)), "r"(256u) : "memory");
  __syncthreads();
  for (U round = 0; round < 8; round++) {
    Random r{(L(blockIdx.x) << 32) + 1000u * round + t};
    const U a = at(box + 16 * r.below(512));
    U x[4] = {round, lane, 7, 9};
    if (round % 4 == 0) asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(x[0]) : "r"(a) : "memory");
    if (round % 4 == 1) asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(x[0]), "=r"(x[1]) : "r"(a) : "memory");
    if (round % 4 == 2) asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(a) : "memory");
    if (round % 4 == 3) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(a) : "memory");
    for (U i = 0; i < 4; i++) ((U*)out)[4 * ((blockIdx.x * 8 + round) * blockDim.x + t) + i] = x[i];
  }
}
// Fragments of matrices: loaded from a variable, multiplied, and stored in one
KERNEL fragments(const Byte* in, Byte* out) {
  VARIABLES
  word = 0;
  const U t = threadIdx.x;
  // FP16 factors between -2 and 2, and FP32 numbers to add
  for (U i = t; i < 1024; i += blockDim.x) { const U x = ((const U*)in)[(i + 1024 * blockIdx.x) % 16384]; ((unsigned short*)box)[i] = (unsigned short)((x & 0x83FF) | (12 + x % 4) << 10); }
  for (U i = t; i < 256; i += blockDim.x) ((U*)(box + 2048))[i] = 0;
  __syncthreads();
  if (t < 32) {
    U a[8], b[8], c[8], d[8];
    const U at_a = at(box), at_b = at(box + 1024), at_c = at(box + 2048);
    for (U round = 0; round < 4; round++) {
      asm volatile("wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]), "=r"(a[4]), "=r"(a[5]), "=r"(a[6]), "=r"(a[7]) : "r"(at_a), "r"(16u) : "memory");
      asm volatile("wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]), "=r"(b[4]), "=r"(b[5]), "=r"(b[6]), "=r"(b[7]) : "r"(at_b), "r"(16u) : "memory");
      asm volatile("wmma.load.c.sync.aligned.row.m16n16k16.shared.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;" : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]), "=r"(c[4]), "=r"(c[5]), "=r"(c[6]), "=r"(c[7]) : "r"(at_c), "r"(16u) : "memory");
      asm volatile("wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27, %28, %29, %30, %31};" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]), "r"(c[4]), "r"(c[5]), "r"(c[6]), "r"(c[7]));
      asm volatile("wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8}, %9;" : : "r"(at_c), "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]), "r"(d[4]), "r"(d[5]), "r"(d[6]), "r"(d[7]), "r"(16u) : "memory");
      asm volatile("bar.warp.sync 0xffffffff;" : : : "memory");
    }
  }
  __syncthreads();
  for (U i = t; i < 256; i += blockDim.x) ((U*)out)[256 * blockIdx.x + i] = ((U*)(box + 2048))[i];
}
// One block of a cluster brings pieces to both, at the place of the variables in each
KERNEL cluster(const Byte* in, Byte* out) {
  VARIABLES
  U rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  prepare(&word, 1);
  __cluster_barrier_arrive(), __cluster_barrier_wait();
  const U t = threadIdx.x;
  for (U round = 0; round < 4; round++) {
    if (!t) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 2048;" : : "r"(at(&word)) : "memory");
    if (!t && rank == round % 2)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], 2048, [%2], %3;" : : "r"(at(box + 1024 * round)), "l"(in + 2048 * (blockIdx.x / 2 * 4 + round)), "r"(at(&word)), "h"((uint16_t)3) : "memory");
    meet(&word, round % 2);
    for (U i = t; i < 512; i += blockDim.x) ((U*)out)[512 * (blockIdx.x * 4 + round) + i] = ((U*)(box + 1024 * round))[i] + rank;
    __syncthreads();
    __cluster_barrier_arrive(), __cluster_barrier_wait();
  }
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const std::string part = argv[1];
  Random r{2026};
  std::vector<L> drawn(8192 + 512);
  for (L& x : drawn) x = r.next();
  Gpu<L> in(drawn);
  Gpu<Byte> out(part == "copies" ? 6 * 12 * 128 * 16 : part == "bulk" ? 6 * 8 * 512 : part == "rows" ? 6 * 8 * 128 * 16 : part == "fragments" ? 6 * 1024 : 6 * 4 * 2048);
  launch(6, 128, part == "cluster" ? 2 : 1, part == "bulk" ? 1024 : 0, part == "copies" ? copies : part == "bulk" ? bulk : part == "rows" ? rows : part == "fragments" ? fragments : cluster, (const Byte*)in.p, out.p);
  const std::vector<Byte> all = out.back();
  FILE* const f = fopen(argv[2], "wb");
  return !f || fwrite(all.data(), 1, all.size(), f) != all.size() || fclose(f);
}
