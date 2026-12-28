// Layer 3 Ada Lovelace (sm_89, RTX 4060 Ti, CUDA 13.5) contract tests against real silicon captures:
//   warp       partial masks, width<32, 64-bit shuffle, __activemask, __match_{any,all}_sync, __fns
//   movmatrix  movmatrix.sync.aligned.m8n8.trans.b16 inside real emu::run_grid warp
//   cp_mbar    cp.async src-size<bytes (.ca 4/8/16, .cg 16), wait_all, Ampere mbarrier phase/drop/cp.async
//   atomics    u32/i32/u64/i64, float global-FTZ vs shared-non-FTZ, half2/bf162, .cta/.gpu/.sys scopes
//   simd_bar   all 8 dp2a modes, vabsdiff/vmax/vmin/vset {u2,s2,u4,s4}, named barriers id 0..15
//   blocks_3d  multi-dimensional launch (dim3 x/y/z), linear_tid/thread_idx_3d/block_dim_3d
//   abort_*    strict negative contracts verified via CTest add_abort_test
#include "api.h"
#include "cuda_builtins.h"
#include "ops_ada_l3.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <string>

namespace {
namespace l3 = emu::ops_ada_l3;
using emu::bits;
int failures = 0;

alignas(16) uint8_t g_smem[131072];

void expect(bool ok, const char* what) {
  if (!ok) fprintf(stderr, "ops_ada_l3: %s\n", what), ++failures;
}

void test_warp() {
  uint32_t vals[32], srcs[32], out[32];
  for (uint32_t i = 0; i < 32u; ++i) vals[i] = 100u + i;
  // Exact sm_89 capture: partial mask 0x0000FFFF, width=4/8/16 (lanes 0..15) and 0xFFFF0000 (lanes 16..31)
  for (uint32_t i = 0; i < 32u; ++i) srcs[i] = (i < 16u) ? (i + 5u) : 2u;
  l3::shfl_sync_mask_u32(0x0000FFFFu, 0x0000FFFFu, vals, srcs, 4u, out);
  expect(out[0] == 101u && out[3] == 100u && out[4] == 105u && out[15] == 112u, "shfl_sync lo w=4");
  l3::shfl_sync_mask_u32(0xFFFF0000u, 0xFFFF0000u, vals, srcs, 2u, out);
  expect(out[16] == 116u && out[17] == 116u && out[31] == 130u, "shfl_sync hi w=2");
  l3::shfl_up_mask_u32(0x0000FFFFu, 0x0000FFFFu, vals, 3u, 8u, out);
  expect(out[0] == 100u && out[3] == 100u && out[4] == 101u && out[15] == 112u, "shfl_up lo w=8");
  bool pr[32] = {};
  l3::shfl_up_mask_u32(0xFFFFFFFFu, 0xFFFFFFFFu, vals, 10u, 8u, out, pr);
  expect(out[0] == 100u && out[2] == 102u && out[7] == 107u && out[8] == 108u && out[10] == 110u &&
         !pr[0] && !pr[2] && !pr[7] && !pr[8] && !pr[10],
         "shfl_up delta>=width clamps to self (sm_89 probe_l3_deep)");
  l3::shfl_down_mask_u32(0xFFFFFFFFu, 0xFFFFFFFFu, vals, 10u, 8u, out, pr);
  expect(out[0] == 100u && out[5] == 105u && out[7] == 107u && out[8] == 108u && out[15] == 115u &&
         !pr[0] && !pr[5] && !pr[7] && !pr[8] && !pr[15],
         "shfl_down delta>=width clamps to self (sm_89 probe_l3_deep)");
  l3::shfl_up_mask_u32(0xFFFFFFFFu, 0xFFFFFFFFu, vals, 2u, 8u, out, pr);
  expect(out[0] == 100u && !pr[0] && !pr[1] && out[2] == 100u && pr[2] && !pr[8] && out[10] == 108u && pr[10],
         "shfl_up |p boundary (sm_89 probe_l3_deep)");
  l3::shfl_down_mask_u32(0xFFFFFFFFu, 0xFFFFFFFFu, vals, 2u, 8u, out, pr);
  expect(out[0] == 102u && pr[0] && out[5] == 107u && pr[5] && out[6] == 106u && !pr[6] && !pr[7] && out[8] == 110u && pr[8],
         "shfl_down |p boundary (sm_89 probe_l3_deep)");
  l3::shfl_sync_mask_u32(0xFFFFFFFFu, 0xFFFFFFFFu, vals, srcs, 4u, out, pr);
  expect(out[0] == 101u && pr[0] && out[3] == 100u && pr[3] && out[4] == 105u && pr[4],
         "shfl_idx |p always 1 (sm_89 probe_l3_deep)");
  l3::shfl_up_mask_u32(0x0000FFFFu, 0x0000FFFFu, vals, 3u, 16u, out, pr);
  expect(out[0] == 100u && !pr[0] && !pr[2] && out[3] == 100u && pr[3] && out[15] == 112u && pr[15],
         "shfl_up partial |p (sm_89 probe_l3_deep)");
  l3::shfl_up_mask_u32(0xFFFF0000u, 0xFFFF0000u, vals, 1u, 4u, out);
  expect(out[16] == 116u && out[17] == 116u && out[20] == 120u && out[31] == 130u, "shfl_up hi w=4");
  l3::shfl_down_mask_u32(0x0000FFFFu, 0x0000FFFFu, vals, 3u, 8u, out);
  expect(out[0] == 103u && out[3] == 106u && out[4] == 107u && out[15] == 115u, "shfl_down lo w=8");
  l3::shfl_down_mask_u32(0xFFFF0000u, 0xFFFF0000u, vals, 2u, 4u, out);
  expect(out[16] == 118u && out[17] == 119u && out[20] == 122u && out[31] == 131u, "shfl_down hi w=4");
  l3::shfl_xor_mask_u32(0x0000FFFFu, 0x0000FFFFu, vals, 5u, 16u, out);
  expect(out[0] == 105u && out[3] == 106u && out[4] == 101u && out[15] == 110u, "shfl_xor lo w=16");
  // sm_89 capture: laneMask=19 >= width=16 flips bit 4 into inactive lane -> returns 0
  l3::shfl_xor_mask_u32(0xFFFF0000u, 0xFFFF0000u, vals, 19u, 16u, out);
  expect(out[16] == 0u && out[17] == 0u && out[20] == 0u && out[31] == 0u, "shfl_xor hi inactive src->0");
  // Verified directly on sm_89 (probe_l3_edge3 & probe_l3_deep): SHFL.BFLY checks src <= maxLane (p=1 even when src inactive!)
  l3::shfl_xor_mask_u32(0x55555555u, 0x55555555u, vals, 1u, 32u, out, pr);
  expect(out[0] == 0u && pr[0] && out[2] == 0u && pr[2] && out[30] == 0u && pr[30] && !pr[1],
         "shfl_xor inactive src in-seg->0 with p=1");
  l3::shfl_xor_mask_u32(0xFFFFFFFFu, 0xFFFFFFFFu, vals, 19u, 16u, out, pr);
  expect(out[0] == 100u && !pr[0] && !pr[15] && out[16] == 103u && pr[16] && out[31] == 112u && pr[31],
         "shfl_xor full maxLane rule and |p");
  // 64-bit shfl_{idx,up,down,xor} across width=2,4,8,16,32 (pure mask + real fiber warp_op, sm_89 probe_l3_bonus)
  uint64_t v64[32], r64[32], c64[32], f_idx[32] = {}, f_up[32] = {}, f_dn[32] = {}, f_xor[32] = {}, fw64[32] = {};
  uint32_t idx_srcs[32];
  for (uint32_t i = 0; i < 32u; ++i) {
    v64[i] = (uint64_t(0xA0000000u + i) << 32) | uint64_t(0xB0000000u + i);
    c64[i] = (uint64_t(0xC0000000u + i) << 32) | uint64_t(0xD0000000u + i);
    idx_srcs[i] = i + 3u;
  }
  l3::shfl_xor_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, v64, 5u, 8u, r64);
  expect(r64[0] == 0xA0000005B0000005ull && r64[3] == 0xA0000006B0000006ull &&
         r64[4] == 0xA0000001B0000001ull && r64[31] == 0xA000001AB000001Aull, "shfl_xor u64 w=8");
  l3::shfl_sync_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, c64, idx_srcs, 4u, r64);
  expect(r64[0] == 0xC0000003D0000003ull && r64[3] == 0xC0000002D0000002ull && r64[4] == 0xC0000007D0000007ull,
         "shfl_sync u64 w=4");
  l3::shfl_up_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, c64, 2u, 8u, r64);
  expect(r64[0] == 0xC0000000D0000000ull && r64[1] == 0xC0000001D0000001ull &&
         r64[2] == 0xC0000000D0000000ull && r64[10] == 0xC0000008D0000008ull, "shfl_up u64 w=8");
  l3::shfl_down_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, c64, 5u, 16u, r64);
  expect(r64[0] == 0xC0000005D0000005ull && r64[10] == 0xC000000FD000000Full &&
         r64[11] == 0xC000000BD000000Bull && r64[15] == 0xC000000FD000000Full &&
         r64[16] == 0xC0000015D0000015ull, "shfl_down u64 w=16");
  l3::shfl_xor_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, c64, 1u, 2u, r64);
  expect(r64[0] == 0xC0000001D0000001ull && r64[1] == 0xC0000000D0000000ull && r64[30] == 0xC000001FD000001Full,
         "shfl_xor u64 w=2");
  l3::shfl_xor_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, v64, 5u, 8u, r64);
  emu::shared_region(g_smem, sizeof(g_smem));
  emu::run_grid(dim3(1), dim3(32), 0, [&] {
    uint32_t l = threadIdx.x;
    uint64_t v = (uint64_t(0xA0000000u + l) << 32) | uint64_t(0xB0000000u + l);
    uint64_t c = (uint64_t(0xC0000000u + l) << 32) | uint64_t(0xD0000000u + l);
    fw64[l] = l3::shfl_xor_u64_full(0xFFFFFFFFu, v, 5u, 8u);
    f_idx[l] = l3::shfl_sync_u64_full(0xFFFFFFFFu, c, l + 3u, 4u);
    f_up[l] = l3::shfl_up_u64_full(0xFFFFFFFFu, c, 2u, 8u);
    f_dn[l] = l3::shfl_down_u64_full(0xFFFFFFFFu, c, 5u, 16u);
    f_xor[l] = l3::shfl_xor_u64_full(0xFFFFFFFFu, c, 1u, 2u);
  });
  for (int i = 0; i < 32; ++i) expect(fw64[i] == r64[i], "fiber shfl_xor_u64_full");
  expect(f_idx[0] == 0xC0000003D0000003ull && f_idx[3] == 0xC0000002D0000002ull && f_idx[4] == 0xC0000007D0000007ull,
         "fiber shfl_sync_u64_full w=4");
  expect(f_up[0] == 0xC0000000D0000000ull && f_up[1] == 0xC0000001D0000001ull &&
         f_up[2] == 0xC0000000D0000000ull && f_up[10] == 0xC0000008D0000008ull, "fiber shfl_up_u64_full w=8");
  expect(f_dn[0] == 0xC0000005D0000005ull && f_dn[10] == 0xC000000FD000000Full &&
         f_dn[11] == 0xC000000BD000000Bull && f_dn[15] == 0xC000000FD000000Full &&
         f_dn[16] == 0xC0000015D0000015ull, "fiber shfl_down_u64_full w=16");
  expect(f_xor[0] == 0xC0000001D0000001ull && f_xor[1] == 0xC0000000D0000000ull && f_xor[30] == 0xC000001FD000001Full,
         "fiber shfl_xor_u64_full w=2");
  // 64-bit shfl_up/down delta >= width (same 31u mask rule verified on sm_89)
  l3::shfl_up_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, c64, 10u, 8u, r64);
  expect(r64[0] == c64[0] && r64[2] == c64[2] && r64[8] == c64[8] && r64[10] == c64[10], "shfl_up u64 delta>=width");
  l3::shfl_down_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, c64, 10u, 8u, r64);
  expect(r64[0] == c64[0] && r64[5] == c64[5] && r64[8] == c64[8] && r64[15] == c64[15], "shfl_down u64 delta>=width");
  // Partial-mask 64-bit shuffles (inactive src -> 0, cross-segment XOR maxLane rule)
  l3::shfl_xor_mask_u64(0xFFFF0000u, 0xFFFF0000u, c64, 19u, 16u, r64);
  expect(r64[16] == 0ull && r64[31] == 0ull, "shfl_xor u64 inactive src->0");
  l3::shfl_xor_mask_u64(0xFFFFFFFFu, 0xFFFFFFFFu, c64, 19u, 16u, r64);
  expect(r64[0] == c64[0] && r64[16] == c64[3] && r64[31] == c64[12], "shfl_xor u64 maxLane rule");
  // __activemask & __ballot_sync partial
  expect(l3::activemask_of(0x00015555u) == 0x00015555u, "activemask even<17");
  expect(l3::activemask_of(0x55540000u) == 0x55540000u, "activemask even>=18");
  bool preds[32] = {};
  for (int i = 0; i < 32; ++i) preds[i] = (i & 1) == 0;
  expect(l3::ballot_sync_mask(0x0000FFFFu, 0x0000FFFFu, preds) == 0x00005555u, "ballot partial");
  // __match_any_sync / __match_all_sync (sm_89: bitwise, +0 != -0, distinct NaN payloads!)
  uint32_t mv[32];
  for (uint32_t i = 0; i < 32u; ++i)
    mv[i] = (i < 8u) ? 0x00000000u : (i < 16u) ? 0x80000000u : (i < 24u) ? (0x7FC00000u + (i & 1u)) : 42u;
  l3::match_any_sync_u32(0xFFFFFFFFu, 0xFFFFFFFFu, mv, out);
  expect(out[0] == 0x000000FFu && out[8] == 0x0000FF00u &&
         out[16] == 0x00550000u && out[17] == 0x00AA0000u && out[24] == 0xFF000000u, "match_any u32");
  int pred = -1;
  uint32_t ma = l3::match_all_sync_u32(0xFF000000u, 0xFF000000u, mv, &pred);
  expect(ma == 0xFF000000u && pred == 1, "match_all u32 true");
  ma = l3::match_all_sync_u32(0xFFFF0000u, 0xFFFF0000u, mv, &pred);
  expect(ma == 0u && pred == 0, "match_all u32 false");
  uint64_t mv64[32];
  for (uint32_t i = 0; i < 32u; ++i) mv64[i] = (i < 16u) ? 0x1122334455667788ull : (0x99ull + (i & 1u));
  l3::match_any_sync_u64(0xFFFFFFFFu, 0xFFFFFFFFu, mv64, out);
  expect(out[0] == 0x0000FFFFu && out[16] == 0x55550000u && out[17] == 0xAAAA0000u, "match_any u64");
  expect(l3::match_all_sync_u64(0x0000FFFFu, 0x0000FFFFu, mv64, &pred) == 0x0000FFFFu && pred == 1, "match_all u64 true");
  expect(l3::match_all_sync_u64(0xFFFF0000u, 0xFFFF0000u, mv64, &pred) == 0u && pred == 0, "match_all u64 false");
  // __fns exhaustive table from sm_89 capture
  struct FnsCase { uint32_t m, b; int off; uint32_t w; };
  const FnsCase fcases[] = {
      {0xFFFFFFFFu, 0u, 1, 0u},      {0xFFFFFFFFu, 0u, 2, 1u},      {0xFFFFFFFFu, 0u, 0, 0u},
      {0xFFFFFFFFu, 31u, -1, 31u},   {0xFFFFFFFFu, 31u, 1, 31u},    {0xFFFFFFFFu, 0u, -1, 0u},
      {0xAAAAAAAAu, 0u, 1, 1u},      {0xAAAAAAAAu, 1u, 0, 1u},      {0xAAAAAAAAu, 1u, 1, 1u},
      {0xAAAAAAAAu, 31u, -1, 31u},   {0x00000000u, 0u, 1, 0xFFFFFFFFu},
      {0x80000000u, 31u, 0, 31u},    {0x80000000u, 31u, 1, 31u},    {0x80000000u, 0u, 1, 31u},
      {0x00000001u, 32u, 0, 0xFFFFFFFFu}, {0x00000001u, 0u, 32, 0xFFFFFFFFu},
      {0xFFFFFFFFu, 15u, -16, 0u},   {0xFFFFFFFFu, 15u, 17, 31u},
      {0xAAAAAAAAu, 0u, 0, 0xFFFFFFFFu},
  };
  for (const FnsCase& c : fcases) expect(l3::fns(c.m, c.b, c.off) == c.w, "fns mismatch vs sm_89");
}

void test_movmatrix() {
  uint32_t out[32] = {};
  emu::shared_region(g_smem, sizeof(g_smem));
  emu::run_grid(dim3(1), dim3(32), 0, [&] {
    uint32_t lane = threadIdx.x, r = lane / 4u, c0 = 2u * (lane % 4u);
    uint32_t src = ((r << 8) | c0) | (((r << 8) | (c0 + 1u)) << 16);
    out[lane] = l3::movmatrix_m8n8_trans_b16(src);
  });
  // Exact sm_89 captures: l0=01000000 l1=03000200 l4=01010001 l31=07070607
  expect(out[0] == 0x01000000u && out[1] == 0x03000200u && out[4] == 0x01010001u && out[31] == 0x07070607u, "movmatrix anchors");
  for (uint32_t l = 0; l < 32u; ++l) {
    uint32_t c = l / 4u, r0 = 2u * (l % 4u);
    uint32_t want = ((r0 << 8) | c) | ((((r0 + 1u) << 8) | c) << 16);
    expect(out[l] == want, "movmatrix full 8x8");
  }
  // Exact sm_89 capture preserving NaN/subnormal/-0 bit patterns (probe_l3_bonus)
  uint32_t nan_out[32] = {};
  emu::run_grid(dim3(1), dim3(32), 0, [&] {
    uint32_t l = threadIdx.x;
    uint16_t lo = (l == 0u) ? 0x7C01u : (l == 1u) ? 0x8000u : uint16_t(0x0001u + l);
    uint16_t hi = (l == 0u) ? 0x7FFFu : (l == 1u) ? 0xFC01u : uint16_t(0x0100u + l);
    nan_out[l] = l3::movmatrix_m8n8_trans_b16(uint32_t(lo) | (uint32_t(hi) << 16));
  });
  expect(nan_out[0] == 0x00057C01u && nan_out[4] == 0x01047FFFu, "movmatrix NaN/subnormal/-0 bitwise");
}

void test_cp_mbar() {
  alignas(16) uint8_t src[128], src_odd[48], dst[192] = {};
  for (int i = 0; i < 128; ++i) src[i] = static_cast<uint8_t>(0x10 + i);
  for (int i = 0; i < 48; ++i) src_odd[i] = static_cast<uint8_t>(0x20 + i);
  uint64_t tok0 = 0, tok1 = 0, tok_nc = 0, tseq[6] = {};
  bool p0_before = true, p0_after = false, p1_after = false, p2_before = true, p2_after = false;
  bool nc_before = true, nc_after = false, tw_t0 = false, tw_t3 = false, tw_p1 = false, tw_p0 = true;
  uint64_t bar_init4_word = 0ull, bar_nc2_word = 0ull;
  emu::shared_region(g_smem, sizeof(g_smem));
  emu::run_grid(dim3(1), dim3(32), 256, [&] {
    uint8_t* sm = g_smem;
    uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 192);
    uint64_t* bar_nc = reinterpret_cast<uint64_t*>(sm + 200);
    uint64_t* bar_tk = reinterpret_cast<uint64_t*>(sm + 208);
    uint32_t t = threadIdx.x;
    for (uint32_t i = t; i < 192u; i += blockDim.x) sm[i] = 0xA5u;
    __syncthreads();
    if (t == 0u) {
      l3::copy_async_srcsize(sm + 0,   src + 0,      4u, 2u, l3::CA);
      l3::copy_async_srcsize(sm + 16,  src + 16,     8u, 3u, l3::CA);
      l3::copy_async_srcsize(sm + 32,  src + 32,    16u, 5u, l3::CA);
      l3::copy_async_srcsize(sm + 48,  nullptr,     16u, 0u, l3::CG); // sm_89: src=NULL valid when src-size==0
      l3::copy_async_srcsize(sm + 64,  src + 64,    16u, 12u, l3::CG);
      l3::copy_async_srcsize(sm + 80,  nullptr,     16u, 0u, l3::CA);
      // Odd src-size 1, 7, 15 on both .ca and .cg (sm_89 probe_l3_bonus & probe_l3_deep)
      l3::copy_async_srcsize(sm + 128, src_odd + 0,  16u, 1u, l3::CG);
      l3::copy_async_srcsize(sm + 144, src_odd + 16, 16u, 7u, l3::CG);
      l3::copy_async_srcsize(sm + 160, src_odd + 32, 16u, 15u, l3::CA);
      // Confirm in-flight sentinel 0xA5 before wait_all
      expect(sm[0] == 0xA5u && sm[48] == 0xA5u && sm[64] == 0xA5u && sm[80] == 0xA5u && sm[128] == 0xA5u,
             "cp.async in-flight 0xA5");
      l3::copies_wait_all_srcsize();
      l3::mbar_init(bar, 32u);
      p0_before = l3::mbar_test_wait_parity(bar, 0u);
      l3::mbar_init(bar_nc, 2u);
      tok_nc = l3::mbar_arrive_nocomp(bar_nc, 1u);
      nc_before = l3::mbar_test_wait_parity(bar_nc, 0u);
      (void)l3::mbar_arrive(bar_nc);
      nc_after = l3::mbar_test_wait_parity(bar_nc, 0u);
      l3::mbar_inval(bar_nc);
      // Exact sm_89 token sequence from probe_l3_deep (init=4, arrive, noComplete(2), arrive_drop, 3x arrive)
      l3::mbar_init(bar_tk, 4u);
      bar_init4_word = *bar_tk;
      tseq[0] = l3::mbar_arrive(bar_tk);
      tseq[1] = l3::mbar_arrive_nocomp(bar_tk, 2u);
      bar_nc2_word = *bar_tk;
      tseq[2] = l3::mbar_arrive_drop(bar_tk);
      tw_t0 = l3::mbar_test_wait(bar_tk, tseq[0]);
      tseq[3] = l3::mbar_arrive(bar_tk);
      tseq[4] = l3::mbar_arrive(bar_tk);
      tseq[5] = l3::mbar_arrive(bar_tk);
      tw_t3 = l3::mbar_test_wait(bar_tk, tseq[3]);
      tw_p1 = l3::mbar_test_wait_parity(bar_tk, 1u);
      tw_p0 = l3::mbar_test_wait_parity(bar_tk, 0u);
      l3::mbar_inval(bar_tk);
    }
    __syncthreads();
    if (t == 0u) {
      l3::copy_async_srcsize(sm + 96, src + 96, 16u, 16u, l3::CG);
      l3::mbar_cp_async_arrive(bar);
      expect(sm[96] == 0xA5u, "mbar cp.async still in-flight before all arrive");
    }
    uint64_t tok = l3::mbar_arrive(bar);
    if (t == 0u) tok0 = tok;
    __syncthreads();
    if (t == 0u) p0_after = l3::mbar_test_wait_parity(bar, 0u);
    // Phase 1: lane 31 arrive_drop (so phase 2 expects only 31 lanes)
    if (t == 31u) tok1 = l3::mbar_arrive_drop(bar);
    else (void)l3::mbar_arrive(bar);
    __syncthreads();
    if (t == 0u) {
      p1_after = l3::mbar_test_wait_parity(bar, 1u);
      p2_before = l3::mbar_test_wait_parity(bar, 0u);
    }
    // Phase 2: only 31 threads arrive -> must still complete!
    if (t < 31u) (void)l3::mbar_arrive(bar);
    __syncthreads();
    if (t == 0u) {
      p2_after = l3::mbar_test_wait_parity(bar, 0u);
      l3::mbar_inval(bar);
    }
    __syncthreads();
    for (uint32_t i = t; i < 192u; i += blockDim.x) dst[i] = sm[i];
  });
  // Exact byte patterns verified on sm_89
  expect(dst[0] == 0x10 && dst[1] == 0x11 && dst[2] == 0x00 && dst[3] == 0x00 && dst[4] == 0xA5, "ca 4B src=2");
  expect(dst[16] == 0x20 && dst[18] == 0x22 && dst[19] == 0x00 && dst[23] == 0x00 && dst[24] == 0xA5, "ca 8B src=3");
  expect(dst[32] == 0x30 && dst[36] == 0x34 && dst[37] == 0x00 && dst[47] == 0x00, "ca 16B src=5");
  for (int j = 0; j < 16; ++j) expect(dst[48 + j] == 0x00, "cg 16B src=0");
  for (int j = 0; j < 12; ++j) expect(dst[64 + j] == 0x50 + j, "cg 16B src=12 data");
  for (int j = 12; j < 16; ++j) expect(dst[64 + j] == 0x00, "cg 16B src=12 zero");
  for (int j = 0; j < 16; ++j) expect(dst[80 + j] == 0x00, "ca 16B null src=0");
  for (int j = 0; j < 16; ++j) expect(dst[96 + j] == 0x70 + j, "mbar cg 16B src=16");
  expect(dst[128] == 0x20 && dst[129] == 0x00 && dst[143] == 0x00, "cg 16B odd src=1");
  for (int j = 0; j < 7; ++j) expect(dst[144 + j] == 0x30 + j, "cg 16B odd src=7 data");
  for (int j = 7; j < 16; ++j) expect(dst[144 + j] == 0x00, "cg 16B odd src=7 zero");
  for (int j = 0; j < 15; ++j) expect(dst[160 + j] == 0x40 + j, "ca 16B odd src=15 data");
  expect(dst[175] == 0x00 && dst[176] == 0xA5, "ca 16B odd src=15 zero and guard");
  expect(!p0_before && p0_after && p1_after && !p2_before && p2_after, "mbar phase/drop flips");
  expect((tok0 >> 63) == 0ull && (tok1 >> 63) == 1ull &&
         l3::mbar_pending_count(tok0) >= 1u && l3::mbar_pending_count(tok0) <= 32u &&
         l3::mbar_pending_count(tok1) >= 1u && l3::mbar_pending_count(tok1) <= 32u,
         "mbar arrive phase parity tokens");
  expect(!nc_before && nc_after && (tok_nc >> 32) == 0x7FFFFFFEull, "mbar arrive noComplete");
  expect(bar_init4_word == 0x7FFFFFFC3FFFFFFCull && bar_nc2_word == 0x7FFFFFFF3FFFFFFCull, "mbar init(4)/noComplete SMEM layout");
  expect((tseq[0] >> 32) == 0x7FFFFFFCull && (tseq[1] >> 32) == 0x7FFFFFFDull &&
         (tseq[2] >> 32) == 0x7FFFFFFFull && (tseq[3] >> 32) == 0xFFFFFFFDull &&
         (tseq[4] >> 32) == 0xFFFFFFFEull && (tseq[5] >> 32) == 0xFFFFFFFFull, "mbar tok hi32 sm_89");
  expect(l3::mbar_pending_count(tseq[0]) == 4u && l3::mbar_pending_count(tseq[1]) == 3u &&
         l3::mbar_pending_count(tseq[2]) == 1u && l3::mbar_pending_count(tseq[3]) == 3u &&
         l3::mbar_pending_count(tseq[4]) == 2u && l3::mbar_pending_count(tseq[5]) == 1u, "mbar pending_count sm_89");
  expect(tw_t0 && tw_t3 && tw_p1 && !tw_p0, "mbar test_wait token and parity");
}

void test_atomics() {
  uint32_t u[5] = {5u, 10u, 0xAA00FF55u, 0x12345678u, 7u};
  int32_t s[4] = {-5, -10, 2, INT32_MIN};
  uint64_t u64[8] = {0xFFFFFFFFFFFFFFFEull, 10ull, 20ull, 0xFFFF0000FFFF0000ull,
                     0xF0F00000F0F00000ull, 0x123456789ABCDEF0ull, 1ull, 0x1122334455667788ull};
  int64_t s64[2] = {-5ll, -10ll};
  // Global float atomicAdd FTZ vs shared float atomicAdd non-FTZ (verified on sm_89!)
  uint32_t gf[11] = {0x00000000u, 0x80000000u, 0x80000000u, 0x3F800000u, 0x00000001u,
                     0x7F7FFFFFu, 0xFF800000u, 0x3F800000u, 0x7F800001u, 0x7FC01234u, 0xFFC05678u};
  uint32_t gfb[11] = {0x80000000u, 0x00000000u, 0x80000000u, 0xBF800000u, 0x80000001u,
                      0x7F7FFFFFu, 0x7F800000u, 0x7FC01234u, 0x3F800000u, 0xFFC05678u, 0x3F800000u};
  uint32_t gftz_a[6] = {0x00000001u, 0x00400000u, 0x007FFFFFu, 0x00800000u, 0x00000001u, 0x80000001u};
  uint32_t gftz_b[6] = {0x00000001u, 0x00400000u, 0x00000001u, 0x00000001u, 0x00000000u, 0x00000000u};
  uint32_t sftz_out[6] = {};
  uint32_t h2[7] = {0x80000000u, 0x7C013C00u, 0x7FFF3C00u, 0x7BFF7BFFu, 0x00018001u, 0x3C00FC00u, 0x00010001u};
  uint32_t h2b[7] = {0x00008000u, 0x3C007C01u, 0x3C00FC01u, 0x7BFF0001u, 0x80010001u, 0x7C007C00u, 0x00010001u};
  uint32_t b2[7] = {0x80000000u, 0x7F813F80u, 0x7FFF3F80u, 0x7F7F7F7Fu, 0x00018001u, 0x3F80FF80u, 0x00010001u};
  uint32_t sc[3] = {10u, 20u, 30u};
  emu::shared_region(g_smem, sizeof(g_smem));
  emu::run_grid(dim3(1), dim3(32), 128, [&] {
    if (threadIdx.x != 0u) return;
    expect(l3::atomic_sub_u32(&u[0], 10u) == 5u && u[0] == 4294967291u, "atomic_sub_u32");
    expect(l3::atomic_min_u32(&u[1], 3u) == 10u && u[1] == 3u, "atomic_min_u32");
    expect(l3::atomic_xor_u32(&u[2], 0x0F0F0F0Fu) == 0xAA00FF55u && u[2] == 0xA50FF05Au, "atomic_xor_u32");
    expect(l3::atomic_exch_u32(&u[3], 0xDEADBEEFu) == 0x12345678u && u[3] == 0xDEADBEEFu, "atomic_exch_u32");
    expect(l3::atomic_cas_u32(&u[4], 8u, 99u) == 7u && u[4] == 7u, "atomic_cas_u32 fail");
    expect(l3::atomic_cas_u32(&u[4], 7u, 99u) == 7u && u[4] == 99u, "atomic_cas_u32 ok");
    expect(l3::atomic_min_i32(&s[0], -10) == -5 && s[0] == -10, "atomic_min_i32");
    expect(l3::atomic_max_i32(&s[1], -1) == -10 && s[1] == -1, "atomic_max_i32");
    expect(l3::atomic_add_i32(&s[2], -5) == 2 && s[2] == -3, "atomic_add_i32");
    expect(l3::atomic_sub_i32(&s[3], 5) == INT32_MIN && s[3] == 2147483643, "atomic_sub_i32 wrap");
    expect(l3::atomic_add_u64(&u64[0], 5ull) == 0xFFFFFFFFFFFFFFFEull && u64[0] == 3ull, "atomic_add_u64 wrap");
    expect(l3::atomic_min_u64(&u64[1], 3ull) == 10ull && u64[1] == 3ull, "atomic_min_u64");
    expect(l3::atomic_max_u64(&u64[2], 0xFFFFFFFF00000000ull) == 20ull && u64[2] == 0xFFFFFFFF00000000ull, "atomic_max_u64");
    expect(l3::atomic_and_u64(&u64[3], 0xFF00FF00ull) == 0xFFFF0000FFFF0000ull && u64[3] == 0xFF000000ull, "atomic_and_u64");
    expect(l3::atomic_or_u64(&u64[4], 0x00FF00FFull) == 0xF0F00000F0F00000ull && u64[4] == 0xF0F00000F0FF00FFull, "atomic_or_u64");
    expect(l3::atomic_xor_u64(&u64[5], 0x0FF00FF0ull) == 0x123456789ABCDEF0ull && u64[5] == 0x12345678954CD100ull, "atomic_xor_u64");
    expect(l3::atomic_exch_u64(&u64[6], 0xCAFEBABE12345678ull) == 1ull && u64[6] == 0xCAFEBABE12345678ull, "atomic_exch_u64");
    expect(l3::atomic_cas_u64(&u64[7], 0ull, 1ull) == 0x1122334455667788ull && u64[7] == 0x1122334455667788ull, "atomic_cas_u64 fail");
    expect(l3::atomic_cas_u64(&u64[7], 0x1122334455667788ull, 42ull) == 0x1122334455667788ull && u64[7] == 42ull, "atomic_cas_u64 ok");
    expect(l3::atomic_min_i64(&s64[0], -10ll) == -5ll && s64[0] == -10ll, "atomic_min_i64");
    expect(l3::atomic_max_i64(&s64[1], -1ll) == -10ll && s64[1] == -1ll, "atomic_max_i64");
    // Scopes .cta/.gpu/.sys on global
    expect(l3::atomic_sub_u32(&sc[0], 1u, l3::CTA) == 10u && sc[0] == 9u, "scope CTA");
    expect(l3::atomic_sub_u32(&sc[1], 2u, l3::GPU) == 20u && sc[1] == 18u, "scope GPU");
    expect(l3::atomic_sub_u32(&sc[2], 3u, l3::SYS) == 30u && sc[2] == 27u, "scope SYS");
    // Float global atomicAdd (FTZ + canonical 0x7FFFFFFF NaN)
    const uint32_t gfw[11] = {0u, 0u, 0x80000000u, 0u, 0u, 0x7F800000u, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu};
    for (int i = 0; i < 11; ++i) {
      float f = bits<float>(gf[i]);
      uint32_t prev = bits<uint32_t>(l3::atomic_add_f32(&f, bits<float>(gfb[i])));
      expect(prev == gf[i] && bits<uint32_t>(f) == gfw[i], "global atomic_add_f32");
    }
    const uint32_t gftz_w[6] = {0u, 0u, 0u, 0x00800000u, 0u, 0u};
    for (int i = 0; i < 6; ++i) {
      float f = bits<float>(gftz_a[i]);
      (void)l3::atomic_add_f32(&f, bits<float>(gftz_b[i]));
      expect(bits<uint32_t>(f) == gftz_w[i], "global atomic_add_f32 FTZ");
    }
    // Shared float atomicAdd (non-FTZ: ATOMS.CAST.SPIN on sm_89!)
    float* smf = reinterpret_cast<float*>(g_smem);
    for (int i = 0; i < 6; ++i) {
      smf[i] = bits<float>(gftz_a[i]);
      (void)l3::atomic_add_f32(&smf[i], bits<float>(gftz_b[i]), l3::CTA);
      sftz_out[i] = bits<uint32_t>(smf[i]);
    }
    // half2 & bf162 global atomicAdd (non-FTZ, 0x7FFF NaN)
    const uint32_t h2w[7] = {0u, 0x7FFF7FFFu, 0x7FFF7FFFu, 0x7C007BFFu, 0u, 0x7C007FFFu, 0x00020002u};
    const uint32_t b2w[7] = {0u, 0x7FFF7C01u, 0x7FFFFC01u, 0x7F807F7Fu, 0u, 0x7C00FF80u, 0x00020002u};
    for (int i = 0; i < 7; ++i) {
      uint32_t hv = h2[i], bv = b2[i];
      expect(l3::atomic_add_half2(&hv, h2b[i]) == h2[i] && hv == h2w[i], "atomic_add_half2");
      expect(l3::atomic_add_bf162(&bv, h2b[i]) == b2[i] && bv == b2w[i], "atomic_add_bf162");
    }
    // Shared half2 & bf162 atomicAdd (non-FTZ, sm_89 probe_l3_bonus)
    uint32_t* smh = reinterpret_cast<uint32_t*>(g_smem + 32);
    smh[0] = 0x00010001u; smh[1] = 0x7C018000u; smh[2] = 0x00010001u; smh[3] = 0x7F818000u;
    expect(l3::atomic_add_half2(&smh[0], 0x00010001u, l3::CTA) == 0x00010001u && smh[0] == 0x00020002u, "shared h2 sub");
    expect(l3::atomic_add_half2(&smh[1], 0x3C000000u, l3::CTA) == 0x7C018000u && smh[1] == 0x7FFF0000u, "shared h2 nan");
    expect(l3::atomic_add_bf162(&smh[2], 0x00010001u, l3::CTA) == 0x00010001u && smh[2] == 0x00020002u, "shared bf162 sub");
    expect(l3::atomic_add_bf162(&smh[3], 0x3F800000u, l3::CTA) == 0x7F818000u && smh[3] == 0x7FFF0000u, "shared bf162 nan");
    // 10-case global == shared parity for half2 & bf162 (sm_89 probe_l3_deep)
    const uint32_t ha10[10] = {0x80008000u, 0x80000000u, 0x80010001u, 0x7E123C00u, 0x3C007E12u, 0x7C013C00u, 0x7C00FC00u, 0x7BFFFBFFu, 0x7D007E00u, 0x80017C01u};
    const uint32_t hb10[10] = {0x80000000u, 0x00008000u, 0x00000001u, 0x3C007E12u, 0x7E123C00u, 0x3C007C01u, 0xFC007C00u, 0x7BFFFBFFu, 0x7F007F00u, 0x00017E01u};
    const uint32_t hw10[10] = {0x80000000u, 0x00000000u, 0x80010002u, 0x7FFF7FFFu, 0x7FFF7FFFu, 0x7FFF7FFFu, 0x7FFF7FFFu, 0x7C00FC00u, 0x7FFF7FFFu, 0x00007FFFu};
    const uint32_t ba10[10] = {0x80008000u, 0x80000000u, 0x80010001u, 0x7FC23F80u, 0x3F807FC2u, 0x7F813F80u, 0x7F80FF80u, 0x7F7FFF7Fu, 0x7F817FC0u, 0x80017F81u};
    const uint32_t bb10[10] = {0x80000000u, 0x00008000u, 0x00000001u, 0x3F807FC2u, 0x7FC23F80u, 0x3F807F81u, 0xFF807F80u, 0x7F7FFF7Fu, 0x7FC17FC1u, 0x00017FC1u};
    const uint32_t bw10[10] = {0x80000000u, 0x00000000u, 0x80010002u, 0x7FFF7FFFu, 0x7FFF7FFFu, 0x7FFF7FFFu, 0x7FFF7FFFu, 0x7F80FF80u, 0x7FFF7FFFu, 0x00007FFFu};
    for (int i = 0; i < 10; ++i) {
      uint32_t hg = ha10[i], bg = ba10[i];
      smh[0] = ha10[i]; smh[1] = ba10[i];
      (void)l3::atomic_add_half2(&hg, hb10[i], l3::GPU);
      (void)l3::atomic_add_half2(&smh[0], hb10[i], l3::CTA);
      (void)l3::atomic_add_bf162(&bg, bb10[i], l3::GPU);
      (void)l3::atomic_add_bf162(&smh[1], bb10[i], l3::CTA);
      expect(hg == hw10[i] && smh[0] == hw10[i], "half2 global==shared 10-case");
      expect(bg == bw10[i] && smh[1] == bw10[i], "bf162 global==shared 10-case");
    }
    // Global float atomicAdd FTZ across all 3 scopes (.cta/.gpu/.sys)
    float fs[3] = {bits<float>(0x00000001u), bits<float>(0x00000001u), bits<float>(0x00000001u)};
    (void)l3::atomic_add_f32(&fs[0], bits<float>(0x00000001u), l3::CTA);
    (void)l3::atomic_add_f32(&fs[1], bits<float>(0x00000001u), l3::GPU);
    (void)l3::atomic_add_f32(&fs[2], bits<float>(0x00000001u), l3::SYS);
    expect(bits<uint32_t>(fs[0]) == 0u && bits<uint32_t>(fs[1]) == 0u && bits<uint32_t>(fs[2]) == 0u,
           "global f32 atomicAdd FTZ all scopes");
    // Shared u64/i64 atomics (sm_89 probe_l3_deep)
    uint64_t* smu64 = reinterpret_cast<uint64_t*>(g_smem + 64);
    int64_t* sms64 = reinterpret_cast<int64_t*>(g_smem + 96);
    smu64[0] = 0xFFFFFFFFFFFFFFFEull; smu64[1] = 10ull; smu64[2] = 0xF0F0000000000000ull; smu64[3] = 7ull;
    sms64[0] = -5ll; sms64[1] = -10ll;
    (void)l3::atomic_add_u64(&smu64[0], 5ull, l3::CTA);
    (void)l3::atomic_min_u64(&smu64[1], 3ull, l3::CTA);
    (void)l3::atomic_xor_u64(&smu64[2], 0x0FF0000000000000ull, l3::CTA);
    (void)l3::atomic_cas_u64(&smu64[3], 7ull, 42ull, l3::CTA);
    (void)l3::atomic_min_i64(&sms64[0], -10ll, l3::CTA);
    (void)l3::atomic_max_i64(&sms64[1], -1ll, l3::CTA);
    expect(smu64[0] == 3ull && smu64[1] == 3ull && smu64[2] == 0xFF00000000000000ull && smu64[3] == 42ull &&
           sms64[0] == -10ll && sms64[1] == -1ll, "shared u64/i64 atomics");
  });
  const uint32_t sftz_w[6] = {0x00000002u, 0x00800000u, 0x00800000u, 0x00800001u, 0x00000001u, 0x80000001u};
  for (int i = 0; i < 6; ++i) expect(sftz_out[i] == sftz_w[i], "shared atomic_add_f32 non-FTZ");
}

void test_simd_bar() {
  // Exact sm_89 captures from probe_l3_sm89 & probe_l3_extra
  expect(l3::dp2a_lo_s32_s32(0x80800001u, 0x8080FF01u, 0x7FFFFFFF) == int32_t(0x80007F80u), "dp2a_lo_ss");
  expect(l3::dp2a_hi_s32_s32(0x80800001u, 0x8080FF01u, 0x7FFFFFFF) == int32_t(0x803FBF7Fu), "dp2a_hi_ss");
  expect(l3::dp2a_lo_u32_u32(0x80800001u, 0x8080FF01u, 0x7FFFFFFFu) == 0x807FFF80u, "dp2a_lo_uu");
  expect(l3::dp2a_hi_s32_u32(0x80800001u, 0x8080FF01u, 0x7FFFFFFF) == int32_t(0x7FC0407Fu), "dp2a_hi_su");
  expect(l3::dp2a_lo_s32_s32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFF) == int32_t(0x7FFF0000u), "dp2a_lo_ss2");
  expect(l3::dp2a_hi_s32_s32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFF) == int32_t(0x8000007Fu), "dp2a_hi_ss2");
  expect(l3::dp2a_lo_u32_u32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFFu) == 0x807FFF00u, "dp2a_lo_uu2");
  expect(l3::dp2a_hi_u32_u32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFFu) == 0x807FFF7Fu, "dp2a_hi_uu2");
  expect(l3::dp2a_lo_s32_u32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFF) == int32_t(0x807EFF00u), "dp2a_lo_su2");
  expect(l3::dp2a_hi_s32_u32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFF) == int32_t(0x7FFFFF7Fu), "dp2a_hi_su2");
  expect(l3::dp2a_lo_u32_s32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFF) == int32_t(0x80000000u), "dp2a_lo_us2");
  expect(l3::dp2a_hi_u32_s32(0x80007FFFu, 0x808001FFu, 0x7FFFFFFF) == int32_t(0x7F80007Fu), "dp2a_hi_us2");
  expect(l3::vabsdiffs2(0x7FFF8000u, 0x80007FFFu) == 0xFFFFFFFFu, "vabsdiffs2");
  expect(l3::vabsdiffu2(0x0000FFFFu, 0xFFFF0000u) == 0xFFFFFFFFu, "vabsdiffu2 max");
  expect(l3::vabsdiffs4(0x807F00FFu, 0x7F80FF00u) == 0xFFFF0101u, "vabsdiffs4 max");
  expect(l3::vabsdiffu4(0x00FF807Fu, 0xFF007F80u) == 0xFFFF0101u, "vabsdiffu4 max");
  expect(l3::vabsdiffs2(0x80000000u, 0x00000000u) == 0x80000000u, "vabsdiffs2 INT16_MIN");
  expect(l3::vabsdiffs4(0x80000000u, 0x00000000u) == 0x80000000u, "vabsdiffs4 INT8_MIN");
  expect(l3::vabsdiffu4(0x7FFF8000u, 0x80007FFFu) == 0x01FF01FFu, "vabsdiffu4");
  expect(l3::vabsdiffu2(0xFF00807Fu, 0x01FF7F80u) == 0xFD0100FFu, "vabsdiffu2");
  expect(l3::vabsdiffs4(0xFF00807Fu, 0x01FF7F80u) == 0x0201FFFFu, "vabsdiffs4");
  expect(l3::vmaxs2(0x80800001u, 0x8080FF01u) == 0x80800001u, "vmaxs2");
  expect(l3::vmaxu2(0x80800001u, 0x8080FF01u) == 0x8080FF01u, "vmaxu2");
  expect(l3::vmins2(0x80007FFFu, 0x808001FFu) == 0x800001FFu, "vmins2");
  expect(l3::vminu2(0x80007FFFu, 0x808001FFu) == 0x800001FFu, "vminu2");
  expect(l3::vmaxs4(0x80007FFFu, 0x808001FFu) == 0x80007FFFu, "vmaxs4");
  expect(l3::vmaxu4(0x80007FFFu, 0x808001FFu) == 0x80807FFFu, "vmaxu4");
  expect(l3::vmins4(0x80800001u, 0x8080FF01u) == 0x8080FF01u, "vmins4");
  expect(l3::vminu4(0x80800001u, 0x8080FF01u) == 0x80800001u, "vminu4");
  expect(l3::vseteq2(0x80800001u, 0x8080FF01u) == 0x00010000u, "vseteq2");
  expect(l3::vsetne2(0x80800001u, 0x8080FF01u) == 0x00000001u, "vsetne2");
  expect(l3::vsetlts2(0x7FFF8000u, 0x80007FFFu) == 0x00000001u, "vsetlts2");
  expect(l3::vsetltu2(0x7FFF8000u, 0x80007FFFu) == 0x00010000u, "vsetltu2");
  expect(l3::vsetles2(0x80800001u, 0x8080FF01u) == 0x00010000u, "vsetles2");
  expect(l3::vsetleu2(0x80800001u, 0x8080FF01u) == 0x00010001u, "vsetleu2");
  expect(l3::vsetgts2(0xFF00807Fu, 0x01FF7F80u) == 0x00000000u, "vsetgts2");
  expect(l3::vsetgtu2(0xFF00807Fu, 0x01FF7F80u) == 0x00010001u, "vsetgtu2");
  expect(l3::vsetges2(0x80007FFFu, 0x808001FFu) == 0x00000001u, "vsetges2");
  expect(l3::vsetgeu2(0x80007FFFu, 0x808001FFu) == 0x00000001u, "vsetgeu2");
  expect(l3::vseteq4(0x12345678u, 0x12345678u) == 0x01010101u, "vseteq4");
  expect(l3::vsetne4(0x80007FFFu, 0x808001FFu) == 0x00010100u, "vsetne4");
  expect(l3::vsetgtu4(0x7FFF8000u, 0x80007FFFu) == 0x00010100u, "vsetgtu4");
  expect(l3::vsetles4(0x7FFF8000u, 0x80007FFFu) == 0x00010100u, "vsetles4");
  expect(l3::vsetlts4(0xFF00807Fu, 0x01FF7F80u) == 0x01000100u, "vsetlts4");
  expect(l3::vsetltu4(0xFF00807Fu, 0x01FF7F80u) == 0x00010001u, "vsetltu4");
  expect(l3::vsetleu4(0x80800001u, 0x8080FF01u) == 0x01010101u, "vsetleu4");
  expect(l3::vsetgts4(0x80800001u, 0x8080FF01u) == 0x00000100u, "vsetgts4");
  expect(l3::vsetges4(0x80800001u, 0x8080FF01u) == 0x01010101u, "vsetges4");
  expect(l3::vsetgeu4(0x80800001u, 0x8080FF01u) == 0x01010001u, "vsetgeu4");
  // Named barriers (bar.arrive 1,64 + bar.sync 1,64 + independent bar 15,32)
  l3::NamedBarrierPool pool(96u);
  expect(pool.phase(1u) == 0u && !pool.try_wait(1u, 0u), "bar 1 initial");
  for (uint32_t i = 0; i < 32u; ++i) pool.arrive(1u, 64u);
  expect(pool.phase(1u) == 0u && !pool.try_wait(1u, 0u), "bar 1 half arrived");
  for (uint32_t i = 0; i < 32u; ++i) pool.arrive(15u, 32u);
  expect(pool.phase(15u) == 1u && pool.try_wait(15u, 0u) && pool.phase(1u) == 0u, "bar 15 independent");
  for (uint32_t i = 0; i < 32u; ++i) pool.arrive(1u, 64u);
  expect(pool.phase(1u) == 1u && pool.try_wait(1u, 0u), "bar 1 completes");
}

void test_blocks_3d() {
  uint32_t seen[64] = {};
  uint32_t dims_ok = 0;
  emu::shared_region(g_smem, sizeof(g_smem));
  l3::run_grid_3d(dim3(2, 1, 1), dim3(4, 4, 4), 0, [&] {
    uint3 tid = l3::thread_idx_3d();
    dim3 bd = l3::block_dim_3d();
    uint32_t lin = tid.x + bd.x * (tid.y + bd.y * tid.z);
    if (blockIdx.x == 0u) {
      seen[lin] = (tid.z << 20) | (tid.y << 10) | tid.x;
      if (bd.x == 4u && bd.y == 4u && bd.z == 4u && lin == threadIdx.x) ++dims_ok;
    }
  });
  expect(dims_ok == 64u, "3d blockDim and linear tid");
  expect(seen[0] == 0u && seen[5] == ((1u << 10) | 1u) && seen[63] == ((3u << 20) | (3u << 10) | 3u), "3d coords");
  // Asymmetric non-multiple-of-32 blockDim(5,8,4)=160 with 3D grid (sm_89 probe_l3_deep ORD_3D)
  uint32_t ord[160] = {};
  uint32_t grid_hits = 0u;
  l3::run_grid_3d(dim3(2, 2, 2), dim3(5, 8, 4), 0, [&] {
    uint3 tid = l3::thread_idx_3d();
    uint32_t lin = tid.x + 5u * (tid.y + 8u * tid.z);
    if (blockIdx.x == 1u && blockIdx.y == 1u && blockIdx.z == 1u) {
      ord[lin] = (tid.z << 24) | (tid.y << 16) | (tid.x << 8) | (lin % 32u);
      ++grid_hits;
    }
  });
  expect(grid_hits == 160u && ord[0] == 0x00000000u && ord[5] == 0x00010005u && ord[31] == 0x0006011Fu &&
         ord[32] == 0x00060200u && ord[40] == 0x01000008u && ord[159] == 0x0307041Fu, "3d non-warp x order sm_89");
  // Fallback inside regular 1D emu::run_grid
  emu::run_grid(dim3(1), dim3(32), 0, [&] {
    uint3 tid = l3::thread_idx_3d();
    dim3 bd = l3::block_dim_3d();
    expect(tid.x == threadIdx.x && tid.y == 0u && tid.z == 0u && bd.x == 32u && bd.y == 1u && bd.z == 1u, "1d fallback");
  });
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "warp") test_warp();
  else if (mode == "movmatrix") test_movmatrix();
  else if (mode == "cp_mbar") test_cp_mbar();
  else if (mode == "atomics") test_atomics();
  else if (mode == "simd_bar") test_simd_bar();
  else if (mode == "blocks_3d") test_blocks_3d();
  // Negative / abort contracts
  else if (mode == "l3_shfl_bad_width") { uint32_t v[32] = {}, o[32]; l3::shfl_xor_mask_u32(0xFFFFFFFFu, 0xFFFFFFFFu, v, 1u, 3u, o); }
  else if (mode == "l3_ballot_inactive") { bool p[32] = {}; (void)l3::ballot_sync_mask(0x0000FFFFu, 0xFFFFFFFFu, p); }
  else if (mode == "l3_cg_4b") { emu::shared_region(g_smem, sizeof(g_smem)); uint8_t s[16]={}; emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) l3::copy_async_srcsize(g_smem, s, 4u, 4u, l3::CG); }); }
  else if (mode == "l3_srcsize_gt_bytes") { emu::shared_region(g_smem, sizeof(g_smem)); uint8_t s[16]={}; emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) l3::copy_async_srcsize(g_smem, s, 16u, 17u, l3::CA); }); }
  else if (mode == "l3_mbar_zero") { emu::shared_region(g_smem, sizeof(g_smem)); emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) l3::mbar_init(reinterpret_cast<uint64_t*>(g_smem), 0u); }); }
  else if (mode == "l3_mbar_double_init") { emu::shared_region(g_smem, sizeof(g_smem)); emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) { auto* b=reinterpret_cast<uint64_t*>(g_smem); l3::mbar_init(b, 32u); l3::mbar_init(b, 32u); } }); }
  else if (mode == "l3_mbar_uninit") { emu::shared_region(g_smem, sizeof(g_smem)); emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) (void)l3::mbar_arrive(reinterpret_cast<uint64_t*>(g_smem)); }); }
  else if (mode == "l3_atom_sys_shared") { emu::shared_region(g_smem, sizeof(g_smem)); emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) (void)l3::atomic_sub_u32(reinterpret_cast<uint32_t*>(g_smem), 1u, l3::SYS); }); }
  else if (mode == "l3_atom_weight") { uint32_t w = 7u; emu::weights(&w, sizeof(w)); emu::shared_region(g_smem, sizeof(g_smem)); emu::run_grid(dim3(1), dim3(32), 0, [&]{ if (threadIdx.x==0) (void)l3::atomic_xor_u32(&w, 1u); }); }
  else if (mode == "l3_bar_id_16") { l3::NamedBarrierPool p(64u); p.arrive(16u, 32u); }
  else if (mode == "l3_bar_cnt_mismatch") { l3::NamedBarrierPool p(64u); p.arrive(1u, 32u); p.arrive(1u, 64u); }
  else if (mode == "l3_bar_cnt_nonwarp") { l3::NamedBarrierPool p(64u); p.arrive(1u, 33u); }
  else if (mode == "l3_3d_not_warp") { emu::shared_region(g_smem, sizeof(g_smem)); l3::run_grid_3d(dim3(1), dim3(5, 3, 2), 0, []{}); }
  else if (mode == "l3_3d_z_gt_64") { emu::shared_region(g_smem, sizeof(g_smem)); l3::run_grid_3d(dim3(1), dim3(1, 1, 65), 0, []{}); }
  else if (mode == "l3_3d_gt_1024") { emu::shared_region(g_smem, sizeof(g_smem)); l3::run_grid_3d(dim3(1), dim3(32, 33, 1), 0, []{}); }
  else if (mode == "l3_movmatrix_host") { (void)l3::movmatrix_m8n8_trans_b16(0u); }
  else if (mode == "l3_mbar_inval_pending") { emu::shared_region(g_smem, sizeof(g_smem)); alignas(16) uint8_t s[16]={}; emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) { auto* b=reinterpret_cast<uint64_t*>(g_smem+16); l3::mbar_init(b, 32u); l3::copy_async_srcsize(g_smem, s, 16u, 16u, l3::CG); l3::mbar_cp_async_arrive(b); l3::mbar_inval(b); } }); }
  else if (mode == "l3_mbar_misaligned") { emu::shared_region(g_smem, sizeof(g_smem)); emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) l3::mbar_init(reinterpret_cast<uint64_t*>(g_smem + 4), 32u); }); }
  else if (mode == "l3_mbar_nocomp_complete") { emu::shared_region(g_smem, sizeof(g_smem)); emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) { auto* b=reinterpret_cast<uint64_t*>(g_smem); l3::mbar_init(b, 2u); (void)l3::mbar_arrive_nocomp(b, 2u); } }); }
  else if (mode == "l3_cpasync_dst_misaligned") { emu::shared_region(g_smem, sizeof(g_smem)); alignas(16) uint8_t s[16]={}; emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) l3::copy_async_srcsize(g_smem + 1, s, 16u, 16u, l3::CA); }); }
  else if (mode == "l3_cpasync_src_misaligned") { emu::shared_region(g_smem, sizeof(g_smem)); alignas(16) uint8_t s[32]={}; emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) l3::copy_async_srcsize(g_smem, s + 1, 16u, 1u, l3::CA); }); }
  else if (mode == "l3_cg_8b") { emu::shared_region(g_smem, sizeof(g_smem)); alignas(16) uint8_t s[16]={}; emu::run_grid(dim3(1), dim3(32), 64, [&]{ if (threadIdx.x==0) l3::copy_async_srcsize(g_smem, s, 8u, 8u, l3::CG); }); }
  else if (mode == "l3_shfl_xor_u64_partial") { uint64_t v[32]={}, o[32]; l3::shfl_xor_mask_u64(0x0000FFFFu, 0xFFFFFFFFu, v, 1u, 32u, o); }
  else if (mode == "l3_thread3d_host") { (void)l3::thread_idx_3d(); }
  else return fprintf(stderr, "usage: ops_ada_l3 <mode>\n"), 2;
  printf("ops_ada_l3 %s: failures=%d\n", mode.c_str(), failures);
  return failures ? 1 : 0;
}
