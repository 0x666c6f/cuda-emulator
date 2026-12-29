// SPDX-License-Identifier: Apache-2.0
#ifndef __CUDACC__
#define CUDA_EMU_MAKE_FLOAT4
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_BALLOT_INT
#endif
#include "setup.h"
#ifndef __CUDACC__
#include "integer.h"
#endif
#include "k06_experts.cuh"
#include "columns.inc"

#ifndef __CUDACC__
namespace {
alignas(128) thread_local U smem[32768];
}
#endif

// One expert. An ordinary plane, a plane with two far rows per eight,
// and a crowded plane exercise both code paths and the two scale layouts.
constexpr U record = kRecord / 4, routes = Pass::Routes, nsmall = 4;
constexpr U act = routes * kMid / 2, meta = record + act;
constexpr U info = 3 + 3 * routes, count = kLat * (nsmall * 2 + routes);

template <int Order>
static void small(ExpP p) {
  constexpr U R = Order == O_LINE ? 1u : 2u, steps = 16 * R, halves = steps * 2, threads = kWarps * 32;
  constexpr U bytes = 4u * (halves * 8u * kPack + halves * 8u + kWarps * 8u * kOut + 3u) +
                      R * kDeltas + threads * steps * 2u + halves;
  constexpr U blocks = nsmall * (kLat / kTile) / R;
  constexpr U ahead = Order == O_LINE ? 4u : 2u;
#ifdef __CUDACC__
  check(cudaFuncSetAttribute(k_w2_columns<Order, ahead, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)kColSmemLimit));
  k_w2_columns<Order, ahead, true><<<blocks, threads, bytes>>>(p);
  check(cudaGetLastError());
#else
  emu::run_grid(blocks, threads, bytes, [&] { k_w2_columns<Order, ahead, true>(p); });
#endif
}

int main() {
  Words in(meta + info + 1);
  U seed = 0x7d4949a3u;
  for (U j = kW2 / 4; j < (kW2 + kCodes) / 4; ++j) in[j] = step(seed);
  auto* planes = reinterpret_cast<uint8_t*>(in.data()) + kW2 + kCodes;
  for (U plane = 0; plane < 3; ++plane) {
    auto* a = planes + plane * kPart;
    if (plane == 2) {
      for (U j = 0; j < kPart; ++j) a[j] = 114 + step(seed) % 8;
    } else {
      for (U j = 0; j < kDeltas; ++j) a[j] = (uint8_t)step(seed);
      for (U j = 0, index = 0; j < kTile; ++j) {
        if (plane == 1 && j % 4 == 2) {
          a[kBaseAt + j] = kFar;
          a[kFarNoAt + j] = index;
          for (U k = 0; k < kGroups; ++k) a[kFarAt + index * kGroups + k] = 113 + (k + j) % 9;
          ++index;
        } else a[kBaseAt + j] = 114 + step(seed) % 4;
      }
      memset(a + kMarkAt, kFar, kGroups);
    }
  }
  for (U j = record; j < meta; ++j) {
    U x = step(seed), keep = step(seed);
    U mask = ((keep & 3) ? 0u : 0xffffu) | ((keep & 12) ? 0u : 0xffff0000u);
    in[j] = (0x34003400u | (x & 0x87ff87ffu)) & mask;
  }
  in[meta] = 1;
  in[meta + 1] = 0;
  in[meta + 2] = nsmall;
  for (U j = 0; j < routes; ++j) {
    in[meta + 3 + j] = j;
    in[meta + 3 + routes + j] = 0;
    in[meta + 3 + 2 * routes + j] = 0x3e000000 | (step(seed) & 0x00ffffffu);
  }
  in[meta + info] = routes;
  save("columns.in", in);
  const U tail = 32;
  Buffers mem(in, count + tail, record);
  ExpP p{};
  p.rec = reinterpret_cast<const uint8_t*>(mem.x);
  p.stride = kRecord;
  p.off_codes = kW2;
  p.off_scales = kW2 + kCodes;
  p.x = reinterpret_cast<const BF*>(mem.x + record);
  p.g_size = reinterpret_cast<const int32_t*>(mem.x + meta);
  p.g_expert = p.g_size + 1;
  p.g_count = p.g_size + 2;
  p.g_token = p.g_size + 3;
  p.g_slot = p.g_token + routes;
  p.g_weight = reinterpret_cast<const float*>(p.g_slot + routes);
  p.top_k = 1; p.n_experts = 1; p.maxg = 1;
  p.n = kLat; p.k_lat = kLat; p.k = kMid;
  p.slots = nsmall; p.rows = nsmall;
  p.y = reinterpret_cast<float*>(mem.y);
  p.next = mem.y + count;
  p.other = p.next + 1;
#ifdef __CUDACC__
  check(cudaMemset(mem.y + count, 0, 6 * 4));
#else
  emu::shared_region(smem, sizeof(smem));
  memset(mem.y + count, 0, 6 * 4);
#endif
  small<O_LINE>(p);
  p.y += nsmall * kLat;
  p.next += 2;
  p.other += 2;
  small<O_TILE>(p);
  p.y += nsmall * kLat;
  p.next += 2;
  p.other += 2;
  p.g_count = reinterpret_cast<const int32_t*>(mem.x + meta + info);
  p.rows = routes; p.slots = routes;
  const U bytes = Pass::smem(1), blocks = Pass::Subs, threads = Pass::W * 32;
#ifdef __CUDACC__
  check(cudaFuncSetAttribute(k_w2_columns_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kColSmemLimit));
  k_w2_columns_gemm<<<blocks, threads, bytes>>>(p);
  check(cudaGetLastError());
#else
  emu::run_grid(blocks, threads, bytes, [&] { k_w2_columns_gemm(p); });
#endif
  Words out = mem.result();
  save("columns.out", out);
  finite_output(out, 0, count);
  for (U j = count + 6; j < count + tail; ++j)
    if (out[j] != guard) return 9;
  for (U j = 0; j < 3; ++j) {
    U take = out[count + 2 * j], other = out[count + 2 * j + 1];
    printf("queue %u next %u other %u\n", j, take, other);
    if (j < 2 && take != ((2 * blocks * nsmall) >> j)) return 10;
    if (j == 2 && take != 2 * blocks) return 11;
    if (other != 0) return 12;
  }
  U changed = 0;
  for (U j = 0; j < nsmall * kLat; ++j)
    changed += out[nsmall * kLat + j] != out[2 * nsmall * kLat + j];
  if (changed) return 13;
  printf("tile and gemm agree on %u common words\n", nsmall * kLat);
}
