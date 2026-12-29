// SPDX-License-Identifier: Apache-2.0
// Tiles of tensors: what must stop with a message, and what must not. The emulator alone. tile_stops NUMBER, linked with the race check or without.
#include "common.h"

constexpr U kWarp = 32;
alignas(128) static Byte tensor[1 << 14];
alignas(128) static Byte maps_[512];
#define EXPECT(N) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" : : "r"(word), "r"((U)(N)) : "memory")
#define TILE(X, Y) asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" : : "r"(to), "l"(map), "r"(word), "r"(X), "r"(Y) : "memory")
#define OUT(X, Y) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];" : : "l"(map), "r"(to), "r"(X), "r"(Y) : "memory")

static void wait(U word) {
  for (U yes = 0; !yes;) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word) : "memory");
}

static void one(int number) {
  SHARED
  const U t = threadIdx.x, word = at(smem), edited = at(smem + 128);
  U to = at(smem + 1024);
  L map = (L)maps_;
  if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(word) : "memory");
  __syncthreads();
  if (number == 0 || number == 22 || number == 23 || number == 24) {  // rows of 16 bytes in lines of 64: the lanes read a row, before the wait or after it, or what is between the rows
    if (!t) { EXPECT(64); TILE(0, 0); }
    U sum = 0;
    if (number == 0 || number == 22) wait(word);
    for (U i = 0; i < 4; i++) sum += *(volatile U*)(smem + 1024 + 64 * (t % 4) + (number == 24 ? 32 : 0) + 4 * i);
    if (number > 22) wait(word);
    *(U*)(tensor + 8192 + 4 * t) = sum;
    return;
  }
  if (number == 21) {  // one lane alone does what the warp must do together
    if (!t) {
      for (U i = 0; i < 16; i++) ((L*)(smem + 128))[i] = ((L*)map)[i];
      asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.cta.sync.aligned [%0], [%1], 128;" : : "l"(map + 128), "r"(edited) : "memory");
    } else __syncwarp(0xFFFFFFFEu);
    return;
  }
  if (t) return;
  switch (number) {
    case 1: map += 32; TILE(0, 0); break;
    case 4: to += 64; TILE(0, 0); break;
    case 5: TILE(2, 0); break;
    case 6: OUT(0, -1); break;
    case 10: case 20: OUT(0, 0); break;
    case 9: asm volatile("tensormap.replace.tile.swizzle_mode.global.b1024.b32 [%0], 0;" : : "l"(map) : "memory"); [[fallthrough]];
    case 3: case 8: asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {0, 0, 0}], [%2];" : : "r"(to), "l"(map), "r"(word) : "memory"); break;
    case 11: case 29: asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.max.tile.bulk_group [%0, {0, 0}], [%1];" : : "l"(map), "r"(to) : "memory"); break;
    case 12: asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {0, 0, 1, 2, 3}], [%2];" : : "r"(to), "l"(map), "r"(word) : "memory"); break;
    case 13:
      for (U i = 0; i < 16; i++) ((L*)(smem + 128))[i] = ((L*)map)[i];
      map = (L)(smem + 128);
      TILE(0, 0);
      break;
    case 15: case 25: {  // rank 0 into the memory of rank 1
      const U rank = __clusterRelativeBlockRank();
      __cluster_barrier_arrive();
      __cluster_barrier_wait();
      const U there = at(__cluster_map_shared_rank(smem + 1024, 1)), other = at(__cluster_map_shared_rank(smem, 1));
      if (!rank) asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {0, 0}], [%2];" : : "r"(there), "l"(map), "r"(other) : "memory");
      __cluster_barrier_arrive();
      __cluster_barrier_wait();
      break;
    }
    case 30: EXPECT(64); asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {0, 0}], [%2];" : : "r"(to), "l"(map), "r"(word) : "memory"); wait(word); break;
    case 26: OUT(0, 0); break;
    case 28: TILE(64, 0); break;
    case 16: EXPECT(80); TILE(0, 0); wait(word); break;
    case 17: asm volatile("tensormap.replace.tile.box_dim.global.b1024.b32 [%0], 1, %1;" : : "l"(map), "r"(257) : "memory"); break;
    case 18: asm volatile("tensormap.replace.tile.elemtype.global.b1024.b32 [%0], 2;" : : "l"(map) : "memory"); break;
    default: TILE(0, 0);
  }
}

int main(int, char** argv) {
  const int number = atoi(argv[1]);
  cuInit(0);
  for (U i = 0; i < 8192; i++) tensor[i] = Byte(i * 5 + 1);
  CUtensorMap& m = *(CUtensorMap*)maps_;
  const bool padded = number == 26 || number == 28 || number == 29;
  const cuuint64_t dim[] = {padded ? 128u : 16u, 16, 2}, stride[] = {512, 8192};
  const cuuint32_t box[] = {U(padded ? 128 : number == 14 ? 1 : number == 25 ? 32 : number == 8 || number == 9 ? 2 : 4), 4, 1}, step[] = {1, 1, 1};
  const int lower[] = {0}, upper[] = {0};
  const bool sliced = number == 8 || number == 9;
  const int swizzle = number == 7 ? 6 : number == 10 ? 5 : number == 15 || number == 30 ? 4 : padded || number == 25 ? 3 : sliced ? 1 : 2, type = number == 14 || number == 25 ? 13 : padded ? 14 + (number > 27) : number == 11 ? 7 : number == 18 ? 11 : 2;
  CUresult e = CUDA_SUCCESS;
  if (number == 19) e = cuTensorMapEncodeIm2col(&m, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, tensor, dim, stride, lower, upper, 4, 4, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  else if (number != 2) e = cuTensorMapEncodeTiled(&m, CUtensorMapDataType(type), sliced ? 3 : 2, tensor, dim, stride, box, step, CUtensorMapInterleave(sliced ? number - 7 : 0), CUtensorMapSwizzle(swizzle), CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (e != CUDA_SUCCESS) return printf("no map: %d\n", int(e)), 3;
  const auto ready = [] {
    alignas(1024) static thread_local Byte region[1 << 14];
    emu::shared_region(region, sizeof region);
  };
  ready();
  const bool two = number == 15 || number == 25;
  emu::blocks_together(two ? 2 : 1, ready, 1u << 18);
  if (two) emu::run_grid(dim3(2), dim3(kWarp), dim3(2), 4096, [=] { one(number); });
  else emu::run_grid(1, kWarp, 4096, [=] { one(number); });
  puts("done");
}
