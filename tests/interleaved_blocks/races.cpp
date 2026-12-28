// SPDX-License-Identifier: Apache-2.0
// Tests shared_races under ABI 3 interleaved block execution.
#include "api.h"
#include "cuda_builtins.h"
#include "shared_races.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
constexpr uint32_t kSmem = 1024;
alignas(128) uint8_t shared[kSmem + 4096];
alignas(16) uint32_t cp_src[4][64][4];
__shared__ uint32_t s_reg[64];
__shared__ uint32_t s_unreg[64];
volatile uint32_t sink;
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  emu::shared_static_clear();
  emu::shared_static(s_reg, sizeof s_reg);
  emu::set_active_blocks(2);
  if (argc != 2) return 2;
  const std::string mode = argv[1];
  uint32_t* const ds = reinterpret_cast<uint32_t*>(shared);
  if (mode == "values") {
    for (uint32_t b = 0; b < 4; ++b)
      for (uint32_t t = 0; t < 64; ++t)
        for (uint32_t j = 0; j < 4; ++j) cp_src[b][t][j] = 100000u * (b + 1u) + 100u * t + j;
    emu::B.rng = 13;
    emu::run_grid(4, 64, kSmem, [&] {
      const uint32_t b = blockIdx.x, t = threadIdx.x;
      ds[t] = b * 100u + t;
      s_reg[t] = b * 1000u + t;
      __syncthreads();
      if (ds[t ^ 33u] != b * 100u + (t ^ 33u)) emu::stop("dynamic shared mismatch");
      if (s_reg[t ^ 33u] != b * 1000u + (t ^ 33u)) emu::stop("static shared mismatch");
      __syncthreads();
      emu::copy_async(ds + 4u * t, cp_src[b][t], 16);
      emu::copies_commit();
      emu::block_yield();
      emu::copies_wait<0>();
      __syncthreads();
      for (uint32_t j = 0; j < 4; ++j)
        if (ds[4u * (t ^ 1u) + j] != cp_src[b][t ^ 1u][j]) emu::stop("interleaved cp.async 16B mismatch");
      __syncthreads();
      emu::copy_async(ds + 2u * t, cp_src[b][t], 8);
      emu::copies_commit();
      emu::block_yield();
      emu::copies_wait<0>();
      __syncthreads();
      if (ds[2u * (t ^ 1u) + 1u] != cp_src[b][t ^ 1u][1]) emu::stop("interleaved cp.async 8B mismatch");
      __syncthreads();
      emu::copy_async(ds + t, cp_src[b][t], 4);
      emu::copies_commit();
      emu::block_yield();
      emu::copies_wait<0>();
      __syncthreads();
      if (ds[t ^ 1u] != cp_src[b][t ^ 1u][0]) emu::stop("interleaved cp.async 4B mismatch");
    });
    return emu::shared_accesses_checked() > 0 ? 0 : 1;
  }
  if (mode == "interleaved_cpasync_4b_race") {
    for (uint32_t b = 0; b < 2; ++b)
      for (uint32_t t = 0; t < 64; ++t) cp_src[b][t][0] = 7u + b + t;
    emu::run_grid(2, 64, kSmem, [&] {
      const uint32_t b = blockIdx.x, t = threadIdx.x;
      emu::copy_async(ds + t, cp_src[b][t], 4);
      emu::copies_commit();
      __syncthreads();
      sink = ds[t ^ 1u];
      __syncthreads();
      emu::copies_wait<0>();
    });
    return 2;
  }
  if (mode == "interleaved_cpasync_race") {
    for (uint32_t b = 0; b < 2; ++b)
      for (uint32_t t = 0; t < 64; ++t)
        for (uint32_t j = 0; j < 4; ++j) cp_src[b][t][j] = 7u + b + t + j;
    emu::run_grid(2, 64, kSmem, [&] {
      const uint32_t b = blockIdx.x, t = threadIdx.x;
      emu::copy_async(ds + 4u * t, cp_src[b][t], 16);
      emu::copies_commit();
      __syncthreads();
      sink = ds[4u * (t ^ 1u) + 3u];
      __syncthreads();
      emu::copies_wait<0>();
    });
    return 2;
  }
  if (mode == "interleaved_static_race") {
    emu::run_grid(2, 64, kSmem, [&] {
      s_reg[threadIdx.x] = threadIdx.x;
      sink = s_reg[threadIdx.x ^ 1u];
    });
    return 2;
  }
  if (mode == "interleaved_unreg_tls") {
    emu::run_grid(2, 64, kSmem, [&] {
      s_unreg[threadIdx.x] = threadIdx.x;
      sink = s_unreg[threadIdx.x ^ 1u];
    });
    return 2;
  }
  return 2;
}
