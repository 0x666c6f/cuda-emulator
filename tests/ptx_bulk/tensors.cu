// SPDX-License-Identifier: Apache-2.0
// Tiles of tensors and tensor maps. The same source runs on a GB10 with nvcc (README.md) and through tools/inline_ptx.py.
//   tensors loads|stores|maps|tiles_cluster|packed OUT
#include "common.h"
#include <string>

/* ---- drawn cases: a tensor, a box and a place, often over an edge ---- */

constexpr U kTile = 5120, kBarrier = 6144, kGlobal = 8192, kSource = 1 << 20;
struct Case {
  L dim[5], stride[4];
  U rank, type, box[5], step[5], interleave, swizzle, fill, base, bytes, how;
  int at[5];
};
struct alignas(128) In {
  CUtensorMap map, other;
  Case c, was;
};
enum Mode { kPlain, kSteps, kSwizzles, kSlices, kFour };
const U kSize[] = {1, 2, 4, 4, 8, 8, 2, 4, 8, 2, 4, 4, 4};  // of the types of CUtensorMapDataType

// `store`: what a GB10 stops at when a tile goes out is left out, and the tensor fits into kGlobal.
Case drawn(Random& r, Mode mode, bool store, U most, int type = -1) {
  for (;;) {
    Case c = {};
    c.rank = mode == kFour ? 2 : mode == kSlices ? 3 + r.below(3) : 1 + r.below(5);
    c.type = type < 0 ? r.below(13) : U(type);
    const U e = kSize[c.type];
    c.interleave = mode == kSlices ? 1 + r.below(2) : 0;
    c.swizzle = mode == kSwizzles || (mode == kFour && r.below(2)) ? 1 + r.below(store ? 4 : 5) : c.interleave == 2;
    const U inner = c.swizzle == 0 ? 256 : 16u << (c.swizzle > 3 ? 3 : c.swizzle);
    U total;
    if (c.interleave) c.box[0] = 1 + r.below(24), total = c.box[0] * (8u << c.interleave);
    else {
      do c.box[0] = 16 * (1 + r.below(inner / 16)) / e;
      while (c.box[0] > 256);
      total = c.swizzle ? inner : c.box[0] * e;
    }
    for (U i = 1; i < c.rank; i++) {
      U n = most / total;
      n = n > 24 ? 24 : n < 1 ? 1 : n;
      c.box[i] = mode == kFour ? 1 : 1 + r.below(r.below(3) || n < 3 ? n : 3);
      total *= c.box[i];
    }
    for (U& s : c.step) s = 1;
    if (mode == kSteps || (mode == kSlices && r.below(2)))
      for (U i = mode == kSlices ? 0 : 1; i < c.rank; i++) c.step[i] = r.below(2) ? 1 + r.below(8) : 1;
    if (total * (mode == kFour ? 4 : 1) > most) continue;
    for (U i = 0; i < c.rank; i++) c.dim[i] = 1 + r.below(2 * c.box[i] + 8);
    const U unit = c.interleave == 2 ? 32 : 16;
    L end = ((c.interleave ? unit : e) * c.dim[0] + unit - 1) / unit * unit + unit * r.below(3);
    for (U i = 0; i + 1 < c.rank; i++) c.stride[i] = end, end = end * (c.dim[i + 1] + r.below(2));
    if (end > (store ? kGlobal : kSource)) continue;
    const auto place = [&](U i) {
      const int d = int(c.dim[i]), b = int(c.box[i]);
      const int x = r.below(4) ? int(r.below(U(d))) : int(r.below(U(d + 2 * b + 2))) - b - 1;
      return store && x < 0 ? 0 : x;
    };
    for (U i = 0; i < c.rank; i++) c.at[i] = place(i);
    if (mode == kFour)
      for (U i = 2; i < 5; i++) c.at[i] = place(1);
    if (!r.below(16)) c.at[c.rank > 1 ? 1 + r.below(c.rank - 1) : 0] = c.rank == 1 ? 1 << 30 : r.below(2) || store ? 0x7fffffff - int(r.below(3)) : int(0x80000000u) + int(r.below(3));
    if (!c.interleave) c.at[0] = c.at[0] / int(16 / e) * int(16 / e);
    c.fill = c.type >= 6 && !r.below(3);
    c.base = 128 * r.below(8);
    U rows = 1;
    for (U i = 1; i < c.rank; i++) rows *= c.interleave && i == c.rank - 2 ? 1 : (c.box[i] + c.step[i] - 1) / c.step[i];
    c.bytes = rows * (mode == kFour ? 4 : 1) * (c.interleave ? (c.box[0] + c.step[0] - 1) / c.step[0] * unit : c.box[0] * e);
    return c;
  }
}
// Of a packed type: 13 has 32 elements in 16 bytes, 14 and 15 have 16, which are 8 and 12 bytes in global memory.
Case packed(Random& r, U type, Mode mode, bool store, U most) {
  for (;;) {
    Case c = drawn(r, mode, store, most, 0);
    c.type = type;
    if (type == 13) {
      if (c.swizzle && r.below(4) == 0 && store && c.swizzle >= 3) c.swizzle = 6;
      if (c.interleave && c.dim[0] % 2) continue;  // the driver takes even numbers alone
      if (c.interleave) return c;
      if (c.box[0] > 128 || c.dim[0] >= 1u << 30 || abs(c.at[0]) >= 1 << 30) continue;
      c.box[0] *= 2, c.dim[0] *= 2, c.at[0] *= 2;
      return c;
    }
    const U data = type == 14 ? 8 : 12, with[] = {0, 3, 4, 6};
    c.swizzle = with[r.below(store ? 4 : 3)];
    c.box[0] = 128, c.dim[0] = 128 * (1 + r.below(3)), c.at[0] = 128 * (int(r.below(store ? 4 : 5)) - !store);
    U total = 128, rows = mode == kFour ? 4 : 1;
    for (U i = 1; i < c.rank; i++) total *= c.box[i], rows *= (c.box[i] + c.step[i] - 1) / c.step[i];
    L end = (c.dim[0] / 16 * data + 31) / 32 * 32 + 32 * r.below(3);
    for (U i = 0; i + 1 < c.rank; i++) c.stride[i] = end, end = end * (c.dim[i + 1] + r.below(2));
    if (total * (mode == kFour ? 4 : 1) > most || end > (store ? kGlobal : kSource)) continue;
    c.bytes = rows * 8 * data;
    return c;
  }
}
CUtensorMap encoded(const Case& c, void* tensor) {
  CUtensorMap m;
  const CUresult e = cuTensorMapEncodeTiled(&m, CUtensorMapDataType(c.type), c.rank, tensor, (const cuuint64_t*)c.dim, (const cuuint64_t*)c.stride, c.box, c.step, CUtensorMapInterleave(c.interleave), CUtensorMapSwizzle(c.swizzle),
                                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CUtensorMapFloatOOBfill(c.fill));
  if (e != CUDA_SUCCESS) fprintf(stderr, "cuTensorMapEncodeTiled gives %d\n", int(e)), exit(6);
  return m;
}

/* ---- the instructions ---- */

__device__ inline void ready(U word, U bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(word) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  asm volatile("fence.proxy.async;" : : : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" : : "r"(word), "r"(bytes) : "memory");
}
__device__ inline U came(U word) {
  U yes = 0;
  for (U i = 0; i < 1u << 20 && !yes; i++)
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word) : "memory");
  return yes;
}
#define C1 "{%4}"
#define C2 "{%4, %5}"
#define C3 "{%4, %5, %6}"
#define C4 "{%4, %5, %6, %7}"
#define C5 "{%4, %5, %6, %7, %8}"
#define LOAD(NAME, AT, MORE) \
  asm volatile("cp.async.bulk.tensor." NAME " [%0], [%1, " AT "], [%2]" MORE ";" : : "r"(to), "l"(map), "r"(word), "h"((uint16_t)mask), "r"(at[0]), "r"(at[1]), "r"(at[2]), "r"(at[3]), "r"(at[4]), "l"((L)0) : "memory")
__device__ inline void load(U rank, U to, L map, const int* at, U word) {
  const U mask = 0;
  switch (rank) {
    case 1: LOAD("1d.shared::cta.global.tile.mbarrier::complete_tx::bytes", C1, ""); break;
    case 2: LOAD("2d.shared::cta.global.tile.mbarrier::complete_tx::bytes", C2, ""); break;
    case 3: LOAD("3d.shared::cta.global.mbarrier::complete_tx::bytes.tile", C3, ""); break;
    case 4: LOAD("4d.shared::cta.global.mbarrier::complete_tx::bytes", C4, ""); break;
    case 5: LOAD("5d.shared::cta.global.tile.mbarrier::complete_tx::bytes", C5, ""); break;
    case 6: LOAD("2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes", C5, ""); break;
  }
}
__device__ inline void prefetch(const Case& c, L map) {
  const int* const at = c.at;
  if (c.rank == 2) asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" : : "l"(map), "r"(at[0]), "r"(at[1]) : "memory");
  if (c.rank == 3) asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" : : "l"(map), "r"(at[0]), "r"(at[1]), "r"(at[2]) : "memory");
}
__global__ void loads(const In* all, U four, Byte* out) {
  SHARED
  if (threadIdx.x) return;
  const In& in = all[blockIdx.x];
  const U word = at(smem + kBarrier);
  for (U i = 0; i < kTile; i += 4) *(U*)(smem + i) = 0xC3C3C3C3u;
  asm volatile("prefetch.tensormap [%0];" : : "l"(&in.map) : "memory");
  if (!four) prefetch(in.c, (L)&in.map);
  ready(word, in.c.bytes);
  load(four ? 6 : in.c.rank, at(smem) + in.c.base, (L)&in.map, in.c.at, word);
  const U yes = came(word);
  for (U i = 0; i < kTile; i += 4) *(U*)(out + blockIdx.x * kTile + i) = yes ? *(U*)(smem + i) : 0xDEADDEADu;
}
// The map as a parameter, and coordinates in the text.
__global__ void parameter(const __grid_constant__ CUtensorMap map, U bytes, Byte* out) {
  SHARED
  if (threadIdx.x) return;
  const U word = at(smem + kBarrier);
  for (U i = 0; i < kTile; i += 4) *(U*)(smem + i) = 0xC3C3C3C3u;
  ready(word, bytes);
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {16, -1}], [%2];" : : "r"(at(smem)), "l"(&map), "r"(word) : "memory");
  const U yes = came(word);
  for (U i = 0; i < kTile; i += 4) *(U*)(out + i) = yes ? *(U*)(smem + i) : 0xDEADDEADu;
}

#define STORE(NAME, AT) \
  asm volatile("cp." NAME " [%0, " AT "], [%1];" : : "l"(map), "r"(from), "r"(0), "r"(0), "r"(at[0]), "r"(at[1]), "r"(at[2]), "r"(at[3]), "r"(at[4]) : "memory")
#define RANKS(HEAD, TAIL)                        \
  switch (rank) {                                \
    case 1: STORE(HEAD ".1d" TAIL, C1); break;   \
    case 2: STORE(HEAD ".2d" TAIL, C2); break;   \
    case 3: STORE(HEAD ".3d" TAIL, C3); break;   \
    case 4: STORE(HEAD ".4d" TAIL, C4); break;   \
    case 5: STORE(HEAD ".5d" TAIL, C5); break;   \
  }                                              \
  break;
#define REDUCE(OP) RANKS("reduce.async.bulk.tensor", ".global.shared::cta." OP ".tile.bulk_group")
__device__ inline void send(U op, U rank, L map, const int* at, U from) {
  switch (op) {
    case 0: RANKS("async.bulk.tensor", ".global.shared::cta.tile.bulk_group")
    case 1: REDUCE("add")
    case 2: REDUCE("min")
    case 3: REDUCE("max")
    case 4: REDUCE("inc")
    case 5: REDUCE("dec")
    case 6: REDUCE("and")
    case 7: REDUCE("or")
    case 8: REDUCE("xor")
  }
}
__global__ void stores(const In* all, U op, const Byte* from) {
  SHARED
  if (threadIdx.x) return;
  const In& in = all[blockIdx.x];
  for (U i = 0; i < kTile; i += 4) *(U*)(smem + i) = *(const U*)(from + blockIdx.x * kTile + i);
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  send(op, in.c.rank, (L)&in.map, in.c.at, at(smem) + in.c.base);
  asm volatile("cp.async.bulk.commit_group;" : : : "memory");
  asm volatile("cp.async.bulk.wait_group 0;" : : : "memory");
}

/* ---- tensormap: each field of one map becomes that of another ---- */

#define FIELD(SPACE, C, A, FIELD_, T, X, V) asm volatile("tensormap.replace.tile." FIELD_ SPACE ".b1024." T " [%0], %1;" : : C(A), X(V) : "memory")
#define FIELDS(SPACE, C, A)                                                                                                                                                                              \
  FIELD(SPACE, C, A, "global_address", "b64", "l", tensor);                                                                                                                                              \
  FIELD(SPACE, C, A, "rank", "b32", "r", c.rank - 1);                                                                                                                                                    \
  DIMENSION(SPACE, C, A, 0) DIMENSION(SPACE, C, A, 1) DIMENSION(SPACE, C, A, 2) DIMENSION(SPACE, C, A, 3) DIMENSION(SPACE, C, A, 4)                                                                       \
  PITCH(SPACE, C, A, 0) PITCH(SPACE, C, A, 1) PITCH(SPACE, C, A, 2) PITCH(SPACE, C, A, 3)                                                                                                                 \
  switch (type) { EACH(ONE, SPACE, C, A, "elemtype") case 9: FIELD(SPACE, C, A, "elemtype", "b32", "n", 9); break; case 10: FIELD(SPACE, C, A, "elemtype", "b32", "n", 10); break;                       \
    case 11: FIELD(SPACE, C, A, "elemtype", "b32", "n", 11); break; case 12: FIELD(SPACE, C, A, "elemtype", "b32", "n", 12); break; case 4: FIELD(SPACE, C, A, "elemtype", "b32", "n", 4); break;       \
    case 5: FIELD(SPACE, C, A, "elemtype", "b32", "n", 5); break; case 6: FIELD(SPACE, C, A, "elemtype", "b32", "n", 6); break; case 7: FIELD(SPACE, C, A, "elemtype", "b32", "n", 7); break;           \
    case 8: FIELD(SPACE, C, A, "elemtype", "b32", "n", 8); break; case 13: FIELD(SPACE, C, A, "elemtype", "b32", "n", 13); break; case 14: FIELD(SPACE, C, A, "elemtype", "b32", "n", 14); break;     \
    case 15: FIELD(SPACE, C, A, "elemtype", "b32", "n", 15); break; }                                                                                                                                    \
  switch (c.interleave) { case 0: FIELD(SPACE, C, A, "interleave_layout", "b32", "n", 0); break; case 1: FIELD(SPACE, C, A, "interleave_layout", "b32", "n", 1); break;                                  \
    case 2: FIELD(SPACE, C, A, "interleave_layout", "b32", "n", 2); break; }                                                                                                                             \
  switch (c.swizzle > 3 ? 3 : c.swizzle) { EACH(ONE, SPACE, C, A, "swizzle_mode") }                                                                                                                      \
  if (c.fill) FIELD(SPACE, C, A, "fill_mode", "b32", "n", 1); else FIELD(SPACE, C, A, "fill_mode", "b32", "n", 0);                                                                                       \
  if (c.swizzle >= 3) switch (c.swizzle - 3) { EACH(ONE, SPACE, C, A, "swizzle_atomicity") }
#define EACH(X, SPACE, C, A, NAME) X(SPACE, C, A, NAME, 0) X(SPACE, C, A, NAME, 1) X(SPACE, C, A, NAME, 2) X(SPACE, C, A, NAME, 3)
#define ONE(SPACE, C, A, NAME, V) case V: FIELD(SPACE, C, A, NAME, "b32", "n", V); break;
#define DIMENSION(SPACE, C, A, I)                                                                                                                               \
  if (I < c.rank) {                                                                                                                                             \
    asm volatile("tensormap.replace.tile.box_dim" SPACE ".b1024.b32 [%0], %1, %2;" : : C(A), "n"(I), "r"(c.box[I]) : "memory");                                 \
    asm volatile("tensormap.replace.tile.global_dim" SPACE ".b1024.b32 [%0], %1, %2;" : : C(A), "n"(I), "r"((U)c.dim[I]) : "memory");                           \
    asm volatile("tensormap.replace.tile.element_stride" SPACE ".b1024.b32 [%0], %1, %2;" : : C(A), "n"(I), "r"(c.step[I]) : "memory");                         \
  }
#define PITCH(SPACE, C, A, I) \
  if (I + 1 < c.rank) asm volatile("tensormap.replace.tile.global_stride" SPACE ".b1024.b64 [%0], %1, %2;" : : C(A), "n"(I), "l"(c.stride[I]) : "memory");
// how: 0 edits in shared memory, 1 in place in global memory, 2 a larger rank alone, whose new dimensions have a size of 1
__global__ void maps(const In* all, CUtensorMap* made, L tensor, Byte* out) {
  SHARED
  const bool one = threadIdx.x == 0;
  const In& in = all[blockIdx.x];
  const Case& c = in.c;
  const U type = c.type == 8 ? 9 : c.type == 9 ? 10 : c.type == 10 ? 8 : c.type, word = at(smem + kBarrier);
  CUtensorMap* const here = (CUtensorMap*)(smem + kTile);
  const L there = (L)(made + blockIdx.x);
  if (one) {
    for (U i = 0; i < kTile; i += 4) *(U*)(smem + i) = 0xC3C3C3C3u;
    for (U i = 0; i < 16; i++) (c.how == 1 ? made + blockIdx.x : here)->opaque[i] = in.other.opaque[i];
    if (c.how == 0) { FIELDS(".shared::cta", "r", at(here)) }
    if (c.how == 1) { FIELDS(".global", "l", there) }
    if (c.how == 2) FIELD(".shared::cta", "r", at(here), "rank", "b32", "r", c.rank - 1);
  }
  __syncwarp();
  if (c.how != 1) asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.cta.sync.aligned [%0], [%1], 128;" : : "l"(there), "r"(at(here)) : "memory");
  else asm volatile("fence.proxy.tensormap::generic.release.cta;" : : : "memory");
  if (!one) return;
  asm volatile("fence.proxy.tensormap::generic.acquire.cta [%0], 128;" : : "l"(there) : "memory");
  ready(word, c.bytes);
  load(c.rank, at(smem) + c.base, there, c.at, word);
  const U yes = came(word);
  for (U i = 0; i < kTile; i += 4) *(U*)(out + blockIdx.x * kTile + i) = yes ? *(U*)(smem + i) : 0xDEADDEADu;
}

/* ---- four blocks: one tile for those of a mask, and one from each block into the next ---- */

constexpr U kBlocks = 4, kSecond = 3072;
__global__ void tiles_cluster(const In* all, Byte* out) {
  SHARED
  if (threadIdx.x) return;
  const U rank = __clusterRelativeBlockRank(), round = blockIdx.x / kBlocks;
  const In &in = all[round * (kBlocks + 1)], &mine = all[round * (kBlocks + 1) + 1 + rank], &before = all[round * (kBlocks + 1) + 1 + (rank + kBlocks - 1) % kBlocks];
  const U first = at(smem + kBarrier), second = at(smem + kBarrier + 8), mask = in.c.how;
  for (U i = 0; i < kBarrier; i += 4) *(U*)(smem + i) = 0xC3C3C3C3u;
  ready(first, mask >> rank & 1 ? in.c.bytes : 0);
  ready(second, before.c.bytes);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  {
    const L map = (L)&in.map;
    const U to = at(smem) + in.c.base, word = first;
    const int* const at = in.c.at;
    if (rank == round % kBlocks) switch (in.c.rank) {
      case 1: LOAD("1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C1, ", %3"); break;
      case 2: LOAD("2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C2, ", %3"); break;
      case 3: LOAD("3d.shared::cluster.global.tile.multicast::cluster.mbarrier::complete_tx::bytes", C3, ", %3"); break;
      case 4: LOAD("4d.shared::cluster.global.multicast::cluster.mbarrier::complete_tx::bytes", C4, ", %3"); break;
      case 5: LOAD("5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C5, ", %3"); break;
    }
  }
  {
    const L map = (L)&mine.map;
    const U next = (rank + 1) % kBlocks, to = at(__cluster_map_shared_rank(smem + kSecond, next)) + mine.c.base, word = at(__cluster_map_shared_rank(smem + kBarrier + 8, next));
    const int* const at = mine.c.at;
    switch (mine.c.rank) {
      case 1: LOAD("1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C1, ""); break;
      case 2: LOAD("2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C2, ""); break;
      case 3: LOAD("3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C3, ""); break;
      case 4: LOAD("4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C4, ""); break;
      case 5: LOAD("5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C5, ""); break;
    }
  }
  const U yes = came(first) & came(second);
  for (U i = 0; i < kBarrier; i += 4) *(U*)(out + blockIdx.x * kBarrier + i) = yes ? *(U*)(smem + i) : 0xDEADDEADu;
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

// By the names for a cluster into the block itself.
__global__ void direct(const In* all, U multicast, Byte* out) {
  SHARED
  if (threadIdx.x) return;
  const In& in = all[blockIdx.x];
  const U word = at(smem + kBarrier), to = at(smem) + in.c.base, mask = 1;
  const L map = (L)&in.map;
  const int* const at = in.c.at;
  for (U i = 0; i < kTile; i += 4) *(U*)(smem + i) = 0xC3C3C3C3u;
  ready(word, in.c.bytes);
  switch (in.c.rank + 8 * multicast) {
    case 1: LOAD("1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C1, ""); break;
    case 2: LOAD("2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C2, ""); break;
    case 3: LOAD("3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C3, ""); break;
    case 4: LOAD("4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C4, ""); break;
    case 5: LOAD("5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", C5, ""); break;
    case 9: LOAD("1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C1, ", %3"); break;
    case 10: LOAD("2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C2, ", %3"); break;
    case 11: LOAD("3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C3, ", %3"); break;
    case 12: LOAD("4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C4, ", %3"); break;
    case 13: LOAD("5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster", C5, ", %3"); break;
  }
  const U yes = came(word);
  for (U i = 0; i < kTile; i += 4) *(U*)(out + blockIdx.x * kTile + i) = yes ? *(U*)(smem + i) : 0xDEADDEADu;
}

/* ---- launches ---- */

// The groups of the file: a name, how long it is, and its bytes.
void group(FILE* f, const char* name, const std::vector<Byte>& bytes) {
  char head[32] = {};
  snprintf(head, sizeof head, "%s %zu", name, bytes.size());
  if (fwrite(head, sizeof head, 1, f) != 1) exit(5);
  save(f, bytes);
}
// Numbers of a type, among them many of the special ones.
void numbers(Random& r, U type, std::vector<Byte>& all, size_t from, size_t n) {
  const U e = kSize[type], mantissa = type == 6 ? 10 : type == 9 ? 7 : type == 8 ? 52 : type >= 7 ? 23 : 0;
  const L sign = 1ull << (e * 8 - 1), one = mantissa ? 1ull << mantissa : 1, infinity = mantissa ? (sign - 1) / one * one : sign - 1;
  const L special[] = {0, 1, one - 1, one, one + 1, infinity - 1, infinity, infinity + 1, infinity + one / 2, infinity + one / 2 + 3, sign - 1, infinity / 2 / one * one};
  for (size_t i = 0; i < n; i += e) {
    L v = r.next();
    if (!r.below(3)) {
      v = special[r.below(12)];
      if (r.below(2)) v |= sign;
    } else if (mantissa && r.below(2)) v = (v & (sign | (one - 1))) | (infinity / 2 / one + r.below(5)) * one;
    else if (mantissa && !r.below(4)) v &= sign | (4 * one - 1);  // subnormal numbers and those beside them
    memcpy(&all[from + i], &v, e);
  }
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  FILE* f = fopen(argv[2], "wb");
  if (!f) return 3;
  if (cuInit(0) != CUDA_SUCCESS) return 6;
  const char* part = argv[1];
  Random q{99};
  std::vector<Byte> bytes(kSource);
  for (U i = 0; i < kSource; i += 8) *(L*)&bytes[i] = q.next();
  const char* const modes[] = {"plain", "steps", "swizzles", "slices", "gather4"};
  if (!strcmp(part, "loads")) {
    Gpu<Byte> tensor(bytes);
    for (U mode = 0; mode < 5; mode++) {
      Random r{mode + 1};
      std::vector<In> all(mode == kFour ? 400 : 800);
      for (In& in : all) in.c = drawn(r, Mode(mode), false, 4096), in.map = in.other = encoded(in.c, tensor.p);
      Gpu<In> in(all);
      Gpu<Byte> out(all.size() * kTile);
      launch(U(all.size()), 32, 1, kBarrier + 64, loads, in.p, U(mode == kFour), out.p);
      group(f, modes[mode], out.back());
    }
    std::vector<Byte> each;
    for (U type = 0; type < 13; type++) {
      Case c = {{40, 7}, {512}, 2, type, {16, 5}, {1, 2}, 0, type % 4, type == 7, 0, 16 * kSize[type] * 3, 0, {}};
      if (16 * kSize[type] > 16u << c.swizzle) c.swizzle = kSize[type] == 8 ? 3 : 0;
      Gpu<Byte> out(kTile);
      launch(1, 32, 1, kBarrier + 64, parameter, encoded(c, tensor.p), c.bytes, out.p);
      const std::vector<Byte> got = out.back();
      each.insert(each.end(), got.begin(), got.end());
    }
    group(f, "parameter", each);
  } else if (!strcmp(part, "stores")) {
    const char* const names[] = {"copy", "add", "min", "max", "inc", "dec", "and", "or", "xor"};
    const std::vector<int> types[] = {{-1}, {2, 3, 4, 6, 7, 8, 9, 10, 11, 12}, {2, 3, 4, 5, 6, 9}, {2, 3, 4, 5, 6, 9}, {2}, {2}, {2, 3, 4}, {2, 3, 4}, {2, 3, 4}};
    for (U op = 0; op < 9; op++) {
      const U n = op == 0 ? 1200 : op == 1 ? 800 : 300;
      Random r{op + 20};
      std::vector<In> all(n);
      std::vector<Byte> to(n * kGlobal), from(n * kTile);
      for (U i = 0; i < n; i++) all[i].c = drawn(r, Mode(i % 4), true, 4096, types[op][i / 4 % types[op].size()]);
      for (U i = 0; i < n; i++) numbers(r, all[i].c.type, to, i * size_t(kGlobal), kGlobal), numbers(r, all[i].c.type, from, i * size_t(kTile), kTile);
      Gpu<Byte> tensors(to), source(from);
      for (U i = 0; i < n; i++) all[i].map = all[i].other = encoded(all[i].c, tensors.p + i * size_t(kGlobal));
      Gpu<In> in(all);
      launch(n, 32, 1, kBarrier + 64, stores, in.p, op, source.p);
      group(f, names[op], tensors.back());
    }
  } else if (!strcmp(part, "maps")) {
    Gpu<Byte> tensor(bytes);
    const char* const names[] = {"shared", "global", "rank"};
    for (U how = 0; how < 3; how++) {
      Random r{how + 40};
      std::vector<In> all(500);
      for (In& in : all) {
        do in.c = drawn(r, Mode(how == 2 ? r.below(3) : r.below(4)), false, 4096);
        while (how == 2 && in.c.rank == 5);
        do in.was = drawn(r, Mode(r.below(4)), false, 4096);
        while (in.was.swizzle > 3 || in.was.rank > in.c.rank || (in.was.type > 10 && in.c.type != 7 && in.c.type < 10));  // TF32 goes to FP32 alone, and is still TF32 then
        if (how == 2) in.was = in.c, in.c.rank += 1 + r.below(5 - in.c.rank), in.c.at[in.c.rank - 1] = r.below(4) ? 0 : 1;
        in.c.how = how;
        in.other = encoded(in.was, how == 2 ? tensor.p : tensor.p + 4096), in.map = in.other;
      }
      Gpu<In> in(all);
      Gpu<Byte> out(all.size() * kTile);
      Gpu<CUtensorMap> made(all.size());
      launch(U(all.size()), 32, 1, kBarrier + 64, maps, in.p, made.p, (L)tensor.p, out.p);
      group(f, names[how], out.back());
    }
  } else if (!strcmp(part, "tiles_cluster")) {
    Gpu<Byte> tensor(bytes);
    constexpr U kRounds = 120;
    Random r{60};
    std::vector<In> all(kRounds * (kBlocks + 1));
    for (U i = 0; i < all.size(); i++) {
      do all[i].c = drawn(r, Mode(r.below(4)), false, 2048);
      while (all[i].c.swizzle > 3);
      all[i].map = all[i].other = encoded(all[i].c, tensor.p);
      all[i].c.how = i / (kBlocks + 1) * 7 % 15 + 1;
    }
    Gpu<In> in(all);
    Gpu<Byte> out(kRounds * kBlocks * kBarrier);
    launch(kRounds * kBlocks, 32, kBlocks, kBarrier + 64, tiles_cluster, in.p, out.p);
    group(f, "all", out.back());
  } else if (!strcmp(part, "packed")) {
    Gpu<Byte> tensor(bytes);
    const Mode shapes[] = {kPlain, kSteps, kSwizzles, kSlices};
    const auto draw = [&](Random& r, U type, U i, bool store, U most) {
      return type < 13 ? drawn(r, shapes[i % 4], store, most, int(type)) : packed(r, type, shapes[type > 13 ? i % 2 : i % 4], store, most);
    };
    const char* const in_names[] = {"b4x16", "b4x16_p64", "b6x16_p32"};
    for (U four = 0; four < 2; four++)
      for (U type = 13; type < 16; type++) {
        Random r{type * 2 + four + 70};
        std::vector<In> all(four ? 200 : 600);
        for (U i = 0; i < all.size(); i++) all[i].c = four ? packed(r, type, kFour, false, 4096) : draw(r, type, i, false, 4096), all[i].map = all[i].other = encoded(all[i].c, tensor.p);
        Gpu<In> in(all);
        Gpu<Byte> out(all.size() * kTile);
        launch(U(all.size()), 32, 1, kBarrier + 64, loads, in.p, four, out.p);
        group(f, (std::string(in_names[type - 13]) + (four ? "/gather4" : "/in")).c_str(), out.back());
      }
    for (U multicast = 0; multicast < 2; multicast++) {  // into the block itself: a multicast where the launch has no cluster dimension
      Random r{multicast + 110};
      std::vector<In> all(960);
      for (U i = 0; i < all.size(); i++) all[i].c = draw(r, i / 4 % 16, i, false, 4096), all[i].map = all[i].other = encoded(all[i].c, tensor.p);
      Gpu<In> in(all);
      Gpu<Byte> out(all.size() * kTile);
      launch(U(all.size()), 32, multicast ? 0 : 2, kBarrier + 64, direct, in.p, multicast, out.p);
      group(f, multicast ? "multicast/own" : "cluster/own", out.back());
    }
    const char* const out_names[] = {"b4x16/out", "b6p2x16/out", "64B_atoms/copy", "64B_atoms/add"};
    for (U kind = 0; kind < 4; kind++) {
      const U n = 600, sums[] = {2, 3, 4, 6, 7, 8, 9, 10, 11, 12};
      Random r{kind + 120};
      std::vector<In> all(n);
      std::vector<Byte> to(n * kGlobal), from(n * kTile);
      for (U i = 0; i < n; i++) {
        Case& c = all[i].c;
        if (kind < 2) c = draw(r, kind ? 15 : 13, i, true, 4096);
        else {
          do c = drawn(r, kSwizzles, true, 4096, kind == 2 ? i % 13 : sums[i % 10]);
          while (c.swizzle < 3);
          c.swizzle = 6;
        }
        numbers(r, kind < 2 ? 0 : c.type, to, i * size_t(kGlobal), kGlobal), numbers(r, kind < 2 ? 0 : c.type, from, i * size_t(kTile), kTile);
      }
      Gpu<Byte> tensors(to), source(from);
      for (U i = 0; i < n; i++) all[i].map = all[i].other = encoded(all[i].c, tensors.p + i * size_t(kGlobal));
      Gpu<In> in(all);
      launch(n, 32, 1, kBarrier + 64, stores, in.p, U(kind == 3), source.p);
      group(f, out_names[kind], tensors.back());
    }
    {  // maps that get a packed type, and maps that lose it
      Random r{130};
      std::vector<In> all(600);
      for (U i = 0; i < all.size(); i++) {
        In& in = all[i];
        do {
          const U type = i % 6 < 3 ? 13 + i % 3 : r.below(11), shape = r.below(4);  // one draw a statement: compilers order the arguments of a call as they like
          in.c = draw(r, type, shape, false, 4096);
          const U other = i % 6 < 3 ? r.below(11) : 13 + i % 3, its = r.below(4);
          in.was = draw(r, other, its, false, 4096);
          if (in.c.type > 13) in.c.swizzle = r.below(2) * 3;
        } while (in.was.swizzle > 3 || in.was.rank > in.c.rank);
        in.c.how = i / 6 % 2, in.other = encoded(in.was, tensor.p + 4096), in.map = in.other;
      }
      Gpu<In> in(all);
      Gpu<Byte> out(all.size() * kTile);
      Gpu<CUtensorMap> made(all.size());
      launch(U(all.size()), 32, 1, kBarrier + 64, maps, in.p, made.p, (L)tensor.p, out.p);
      group(f, "maps", out.back());
    }
  } else return 4;
  return fclose(f) ? 5 : 0;
}
