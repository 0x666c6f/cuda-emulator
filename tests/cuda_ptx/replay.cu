// SPDX-License-Identifier: Apache-2.0
// The functions of <cuda/ptx>, by CUDA's own header. The same source runs on a GB10 with nvcc (README.md) and behind nvcc.h. replay OUT
#include <cuda.h>
#include <cuda_runtime.h>

#include <cuda/ptx>

#include "../ptx_bulk/common.h"

namespace p = cuda::ptx;
constexpr U kWords = 4096, kShared = 8192, kBlocks = 4;

__device__ inline U hash(U x) { return (x ^ x >> 15) * 2654435761u + 77; }
__device__ inline void until(L* bar, U parity) {
  while (!p::mbarrier_try_wait_parity(bar, parity)) {}
}

/* ---- one block: what a lane reads of itself, loads and stores, rows of a matrix, barriers and copies ---- */

__global__ void alone(const Byte* in, Byte* out, U* seen) {
  SHARED
  const U t = p::get_sreg_tid_x(), warp = t / 32, lane = p::get_sreg_laneid();
  U n = t * 32;
  const auto see = [&](U v) { seen[n++] = v; };
  see(t), see(lane), see(p::get_sreg_ntid_x()), see(p::get_sreg_nwarpid()), see(p::get_sreg_ctaid_x()), see(p::get_sreg_nctaid_x());
  see(p::get_sreg_lanemask_lt()), see(p::get_sreg_lanemask_ge()), see(p::get_sreg_dynamic_smem_size());
  see(p::elect_sync(~0u)), see(p::elect_sync(0xFFFFFFF0u | 0xFu));
  const Byte* const from = in + t * 64;
  see(p::ld(p::space_global, from));
  see(p::ld(p::space_global, (const uint16_t*)(from + 2)));
  see(p::ld_L2_256B(p::space_global, (const U*)(from + 4)));
  see(p::ld_L1_no_allocate(p::space_global, (const U*)(from + 8)));
  see(U(p::ld_L1_evict_last(p::space_global, (const L*)(from + 16)) >> 7));
  p::st(p::space_global, out + 16384 + t * 64, from[1]);
  p::st(p::space_global, (uint16_t*)(out + 16384 + t * 64 + 2), uint16_t(hash(t)));
  p::st_L1_no_allocate(p::space_global, (U*)(out + 16384 + t * 64 + 4), hash(t + 1));
  p::st_L1_evict_first(p::space_global, (L*)(out + 16384 + t * 64 + 8), L(hash(t + 2)) << 13);
  for (U i = t; i < kShared / 4; i += 64) ((U*)smem)[i] = hash(i);
  __syncthreads();
  U rows[4], two[2];
  p::ldmatrix_m8n8(p::space_shared, rows, (const uint16_t*)(smem + 1024 + 16 * (lane & 7) + 128 * (lane >> 3)));
  p::ldmatrix_m8n8_trans(p::space_shared, two, (const uint16_t*)(smem + 512 + 16 * (lane & 15)));
  see(rows[0]), see(rows[1]), see(rows[2]), see(rows[3]), see(two[0]), see(two[1]);
  __syncthreads();
  p::stmatrix_m8n8((uint16_t*)(smem + 2048 + 512 * warp + 16 * (lane & 7) + 128 * (lane >> 3)), rows);
  __syncthreads();
  L* const bars = (L*)smem;
  if (t == 0) {
    p::mbarrier_init(bars, 1), p::mbarrier_init(p::layout_v0, bars + 1, 65);
    p::fence_mbarrier_init(p::sem_release, p::scope_cluster);
    p::fence_proxy_async();
  }
  __syncthreads();
  for (U round = 0; round < 3; round++) {
    if (t == 0) {
      const L state = p::mbarrier_arrive_expect_tx(p::sem_release, p::scope_cta, p::space_shared, bars, 512);
      see(p::mbarrier_pending_count(state));
      p::cp_async_bulk(p::space_shared, p::space_global, smem + 4096, in + 1024 * round, 512, bars);
      while (!p::mbarrier_try_wait(bars, state)) {}
    }
    until(bars, round & 1);
    if (t == 1) p::mbarrier_arrive(bars + 1, 2u);
    else p::mbarrier_arrive(p::sem_release, p::scope_cta, p::space_shared, bars + 1);
    until(bars + 1, round & 1);
    p::fence(p::sem_acq_rel, p::scope_gpu);
    if (t == 0) {
      p::cp_async_bulk(p::space_global, p::space_shared, out + 512 * round, smem + 4096, 512);
      p::cp_async_bulk_commit_group();
      p::cp_reduce_async_bulk(p::space_global, p::space_shared, p::op_add, (U*)(out + 2048), (const U*)(smem + 4096), 512);
      p::cp_async_bulk_commit_group();
      p::cp_async_bulk_wait_group<1>();
      p::cp_async_bulk_wait_group<0>();
    }
    __syncthreads();
  }
  for (U i = 0; i < 32 && t < 32; i++) *(U*)(out + 4096 + 128 * t + 4 * i) = ((U*)(smem + 2048))[32 * t % 256 + i];
}

/* ---- tiles of tensors, by a map as a parameter and by one that the kernel changes ---- */

__global__ void tiles(const __grid_constant__ CUtensorMap map, const __grid_constant__ CUtensorMap to, CUtensorMap* made, const Byte* other, Byte* out) {
  SHARED
  L* const bar = (L*)smem;
  CUtensorMap* const here = (CUtensorMap*)(smem + 128);
  Byte* const data = smem + 1024;
  const bool one = p::elect_sync(~0u);
  if (one) {
    for (U i = 0; i < 4096; i += 4) *(U*)(data + i) = 0x5A5A5A5Au;
    p::mbarrier_init(bar, 1);
    p::fence_mbarrier_init(p::sem_release, p::scope_cluster);
    p::fence_proxy_async(p::space_shared);
    *here = map;
    p::tensormap_replace_global_address(p::space_shared, here, L(other));
    p::tensormap_replace_box_dim(p::space_shared, here, p::n32_t<1>{}, 3u);
    p::tensormap_replace_swizzle_mode(p::space_shared, here, p::n32_t<2>{});
    const int32_t at[] = {-8, 5};
    p::mbarrier_arrive_expect_tx(p::sem_release, p::scope_cta, p::space_shared, bar, 32 * 6);
    p::cp_async_bulk_tensor(p::space_shared, p::space_global, data, &map, at, bar);
  }
  __syncwarp();
  until(bar, 0);
  p::tensormap_cp_fenceproxy(p::sem_release, p::scope_cta, made, here);
  p::fence_proxy_tensormap_generic(p::sem_acquire, p::scope_cta, made);
  if (one) {
    const int32_t at[] = {4, 2};
    p::mbarrier_arrive_expect_tx(p::sem_release, p::scope_cta, p::space_shared, bar, 32 * 3);
    p::cp_async_bulk_tensor(p::space_shared, p::space_global, data + 512, made, at, bar);
  }
  until(bar, 1);
  __syncwarp();
  if (one) {
    const int32_t at[] = {4, 1}, there[] = {8, 7};
    p::cp_async_bulk_tensor(p::space_global, p::space_shared, &to, at, data + 512);
    p::cp_async_bulk_commit_group();
    p::cp_async_bulk_wait_group_read<0>();
    p::cp_reduce_async_bulk_tensor(p::space_global, p::space_shared, p::op_max, &to, there, data);
    p::cp_async_bulk_commit_group();
    p::cp_async_bulk_wait_group<0>();
    for (U i = 0; i < 4096; i += 4) *(U*)(out + i) = *(U*)(data + i);
  }
}

/* ---- a cluster ---- */

__global__ void together(const Byte* in, U* out) {
  SHARED
  L* const bars = (L*)smem;
  const U rank = p::get_sreg_cluster_ctarank(), size = p::get_sreg_cluster_nctarank(), t = threadIdx.x, next = (rank + 1) % size;
  U* const data = (U*)(smem + 1024);
  if (!t) {
    p::mbarrier_init(bars, 32), p::mbarrier_init(bars + 1, 1);
    p::fence_mbarrier_init(p::sem_release, p::scope_cluster);
    for (U i = 0; i < 512; i++) data[i] = hash(i + rank);
  }
  p::barrier_cluster_arrive(p::sem_release);
  p::barrier_cluster_wait(p::sem_acquire);
  const auto there = [&](auto* q, U r) { return (decltype(q))__cluster_map_shared_rank(q, r); };
  p::mbarrier_arrive_expect_tx(p::sem_release, p::scope_cluster, p::space_cluster, there(bars, next), 12);
  const U mail[] = {hash(blockIdx.x), t};
  p::st_async(there(data + 2 * t, next), mail, there(bars, next));
  p::red_async(p::op_max, there(data + 64 + t % 4, next), hash(t + blockIdx.x), there(bars, next));
  if (!t) {
    p::mbarrier_arrive_expect_tx(p::sem_release, p::scope_cta, p::space_shared, bars + 1, 256);
    if (rank == 1) p::cp_async_bulk(p::space_cluster, p::space_global, data + 128, in + 256 * (blockIdx.x / size), 256, bars + 1, uint16_t((1u << size) - 1));
  }
  until(bars, 0), until(bars + 1, 0);
  if (!t) {
    for (U i = 0; i < 512; i++) out[blockIdx.x * 520 + i] = data[i];
    U* const last = out + blockIdx.x * 520 + 512;
    last[0] = rank, last[1] = size, last[2] = p::get_sreg_is_explicit_cluster(), last[3] = p::get_sreg_clusterid_x(), last[4] = p::get_sreg_nclusterid_x(), last[5] = p::get_sreg_cluster_ctaid_x(),
    last[6] = p::get_sreg_cluster_nctaid_x(), last[7] = 0;
  }
  p::barrier_cluster_arrive();
  p::barrier_cluster_wait();
}

/* ---- launches ---- */

CUtensorMap map_of(void* tensor, U width, U height, U rows) {
  CUtensorMap m;
  const cuuint64_t dim[] = {width, height}, stride[] = {width * 4};
  const cuuint32_t box[] = {8, rows}, step[] = {1, 1};
  if (cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, tensor, dim, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) exit(6);
  return m;
}
int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "wb") : nullptr;
  if (!f) return 2;
  if (cuInit(0) != CUDA_SUCCESS) return 3;
  std::vector<Byte> bytes(kWords * 4);
  U x = 1;
  for (Byte& b : bytes) x = x * 1664525 + 1013904223, b = Byte(x >> 24);
  Gpu<Byte> in(bytes), out(32768), target(4096), got(4096);
  Gpu<U> seen(64 * 32), all(2 * kBlocks * 520);
  Gpu<CUtensorMap> made(1);
  launch(1, 64, 1, kShared, alone, in.p, out.p, seen.p);
  launch(1, 32, 1, kShared, tiles, map_of(in.p, 16, 10, 6), map_of(target.p, 24, 12, 3), made.p, in.p + 4096, got.p);
  launch(2 * kBlocks, 32, kBlocks, kShared, together, in.p, all.p);
  save(f, out.back()), save(f, seen.back()), save(f, target.back()), save(f, got.back()), save(f, all.back());
  return fclose(f) ? 5 : 0;
}
