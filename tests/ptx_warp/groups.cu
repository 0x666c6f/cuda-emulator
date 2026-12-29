// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

using U = uint32_t;
using L = unsigned long long;
struct Inputs { U a, b, p, mask, target; };
struct Results {
  U reg[19], vote[5], match[6], reduction[9], sh[4], handoff;
};
constexpr U rows = 65536, stride = rows;
static_assert(sizeof(Inputs) == 20 && sizeof(Results) == 44 * 4);

__global__ void sweep(const Inputs* src, Results* dst) {
  const U block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const U i = block * blockDim.x + threadIdx.x;
  const Inputs v = src[i];
  const U m = v.mask, a = v.a, p = v.p, t = v.target;
  const L pair = L(v.b) << 32 | a;
  const U j = threadIdx.x & 31u, up = j >= t ? j - t : 0, down = j <= t ? t - j : 0;
  Results& out = dst[i];

#ifdef NATIVE
  out.reg[0] = __activemask();
  out.reg[1] = j;
  out.reg[2] = 1u << j;
  out.reg[3] = out.reg[2] - 1;
  out.reg[4] = out.reg[2] | out.reg[3];
  out.reg[5] = ~out.reg[3];
  out.reg[6] = ~out.reg[4];
  out.reg[7] = threadIdx.x;
  out.reg[8] = threadIdx.y;
  out.reg[9] = threadIdx.z;
  out.reg[10] = blockIdx.x;
  out.reg[11] = blockIdx.y;
  out.reg[12] = blockIdx.z;
  out.reg[13] = blockDim.x;
  out.reg[14] = blockDim.y;
  out.reg[15] = blockDim.z;
  out.reg[16] = gridDim.x;
  out.reg[17] = gridDim.y;
  out.reg[18] = gridDim.z;
  out.vote[0] = __ballot_sync(m, int(p));
  out.vote[1] = __all_sync(m, int(p));
  out.vote[2] = __any_sync(m, int(p));
  out.vote[3] = __uni_sync(m, int(p));
  out.vote[4] = __ballot_sync(m, !p);
  int yes;
  out.match[0] = __match_any_sync(m, a);
  out.match[1] = __match_all_sync(m, a, &yes);
  out.match[2] = yes;
  out.match[3] = __match_any_sync(m, pair);
  out.match[4] = __match_all_sync(m, pair, &yes);
  out.match[5] = yes;
  out.reduction[0] = __reduce_add_sync(m, a);
  out.reduction[1] = __reduce_add_sync(m, int(a));
  out.reduction[2] = __reduce_min_sync(m, a);
  out.reduction[3] = __reduce_min_sync(m, int(a));
  out.reduction[4] = __reduce_max_sync(m, a);
  out.reduction[5] = __reduce_max_sync(m, int(a));
  out.reduction[6] = __reduce_and_sync(m, a);
  out.reduction[7] = __reduce_or_sync(m, a);
  out.reduction[8] = __reduce_xor_sync(m, a);
  out.sh[0] = __shfl_sync(m, a, t);
  out.sh[1] = __shfl_up_sync(m, a, up);
  out.sh[2] = __shfl_down_sync(m, a, down);
  out.sh[3] = __shfl_xor_sync(m, a, j ^ t);
#else
  asm volatile("activemask.b32 %0;" : "=r"(out.reg[0]));
#define GET(J, R) asm volatile("mov.u32 %0, %%" R ";" : "=r"(out.reg[J]))
  GET(1, "laneid");
  GET(2, "lanemask_eq");
  GET(3, "lanemask_lt");
  GET(4, "lanemask_le");
  GET(5, "lanemask_ge");
  GET(6, "lanemask_gt");
  GET(7, "tid.x");
  GET(8, "tid.y");
  GET(9, "tid.z");
  GET(10, "ctaid.x");
  GET(11, "ctaid.y");
  GET(12, "ctaid.z");
  GET(13, "ntid.x");
  GET(14, "ntid.y");
  GET(15, "ntid.z");
  GET(16, "nctaid.x");
  GET(17, "nctaid.y");
  GET(18, "nctaid.z");
#undef GET
  asm volatile("{ .reg .pred p; .reg .pred q; setp.ne.u32 p,%5,0;"
               " vote.sync.ballot.b32 %0,p,%6;"
               " vote.sync.all.pred q,p,%6; selp.u32 %1,1,0,q;"
               " vote.sync.any.pred q,p,%6; selp.u32 %2,1,0,q;"
               " vote.sync.uni.pred q,p,%6; selp.u32 %3,1,0,q;"
               " vote.sync.ballot.b32 %4,!p,%6; }"
               : "=r"(out.vote[0]), "=r"(out.vote[1]), "=r"(out.vote[2]), "=r"(out.vote[3]), "=r"(out.vote[4])
               : "r"(p), "r"(m));
  asm volatile("match.any.sync.b32 %0,%1,%2;" : "=r"(out.match[0]) : "r"(a), "r"(m));
  asm volatile("{ .reg .pred p; match.all.sync.b32 %0|p,%2,%3; selp.u32 %1,1,0,p; }"
               : "=r"(out.match[1]), "=r"(out.match[2]) : "r"(a), "r"(m));
  asm volatile("match.any.sync.b64 %0,%1,%2;" : "=r"(out.match[3]) : "l"(pair), "r"(m));
  asm volatile("{ .reg .pred p; match.all.sync.b64 %0|p,%2,%3; selp.u32 %1,1,0,p; }"
               : "=r"(out.match[4]), "=r"(out.match[5]) : "l"(pair), "r"(m));
#define REDUCE(J, OP) asm volatile("redux.sync." OP " %0,%1,%2;" : "=r"(out.reduction[J]) : "r"(a), "r"(m))
  REDUCE(0, "add.u32");
  REDUCE(1, "add.s32");
  REDUCE(2, "min.u32");
  REDUCE(3, "min.s32");
  REDUCE(4, "max.u32");
  REDUCE(5, "max.s32");
  REDUCE(6, "and.b32");
  REDUCE(7, "or.b32");
  REDUCE(8, "xor.b32");
#undef REDUCE
#define SH(J, MODE, B, C) \
  asm volatile("shfl.sync." MODE ".b32 %0,%1,%2,%3,%4;" : "=r"(out.sh[J]) : "r"(a), "r"(B), "n"(C), "r"(m))
  SH(0, "idx", t, 31);
  SH(1, "up", up, 0);
  SH(2, "down", down, 31);
  SH(3, "bfly", j ^ t, 31);
#undef SH
#endif
  __shared__ U scratch[128];
  scratch[threadIdx.x] = a ^ (j * 0x9e3779b9u);
#ifdef NATIVE
  __syncwarp(m);
#else
  asm volatile("bar.warp.sync %0;" : : "r"(m) : "memory");
#endif
  out.handoff = scratch[threadIdx.x - j + t];
}

#include "capture.h"

static U next(U& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

int main() {
  std::vector<Inputs> src(rows);
  std::vector<Results> dst(rows);
  constexpr U edge[] = {0, 0x80000000u, 1, 0xffffffffu, 0x7fffffffu, 0x7f800000u, 0xff800000u, 0x7f800001u,
                        0xffc00001u, 0x7fffffffu, 0x7fffffu, 0x800000u, 2, 0xdeadbeefu, 7, 0x40000000u};
  constexpr U blocks[] = {0xffffffffu, 0x55555555u, 0xffffu, 1u, 0x80000001u, 0x81081081u, 0xf0f0f0f0u, 0x80808080u};
  U seed = 0xa2e6d993u;
  for (U w = 0; w < rows / 32; ++w) {
    const U partition = w & 8 ? next(seed) : blocks[w & 7];
    const U same = next(seed);
    for (U j = 0; j < 32; ++j) {
      U m = (partition >> j) & 1 ? partition : ~partition;
      if ((w & 31) == 9) m = 1u << j;
      if ((w & 31) == 10) m = 0x01010101u << (j & 7);
      if ((w & 31) == 11) m = 0xfu << (j & 28);
      U t = next(seed) & 31;
      while (!(m & (1u << t))) t = (t + 1) & 31;
      const U kind = w >> 4 & 7;
      const U a = kind == 0 ? same : kind == 1 ? m : kind == 2 ? edge[j & 15] :
                  kind == 3 ? j & 3 : kind == 4 ? j & 1 ? 0u : 0x80000000u : next(seed);
      const U b = kind == 0 ? 0 : kind == 1 ? j & 3 : kind == 3 ? a : next(seed);
      const U c = w >> 7 & 7;
      const U p = c == 0 ? 0 : c == 1 ? 1 : c == 2 ? (j & 1) : c == 3 ? m == partition :
                  c == 4 ? j == 31 : c == 5 ? j == 0 : c == 6 ? 0x80000000u : next(seed) & 0x80000001u;
      src[32 * w + j] = {a, b, p, m, t};
    }
  }
#ifdef NATIVE
  save("native.in", src);
  run(src, dst);
  save("native.out", dst);
#else
  save("groups.in", src);
  run(src, dst);
  save("groups.out", dst);
#endif
}
