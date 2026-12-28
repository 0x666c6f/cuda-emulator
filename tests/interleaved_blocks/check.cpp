// SPDX-License-Identifier: Apache-2.0
// Tests ABI 3 interleaved block execution: cooperative handshakes, per-block shared/static/__syncthreads_or
// isolation, deterministic reproducibility, and global-memory race exposure.
#include "api.h"
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#include "cuda_builtins.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kSmem = 1024;
alignas(128) uint8_t shared[kSmem + 4096];
alignas(16) uint32_t cp_src[4][64][4];
__shared__ uint32_t s_reg[64];

void check(bool ok, const char* msg) {
  if (!ok) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
  }
}

void set_env(const char* k, const char* v) {
  if (v ? setenv(k, v, 1) : unsetenv(k)) exit(2);
}

int values() {
  emu::shared_static_clear();
  emu::shared_static(s_reg, sizeof s_reg);

  // 1. Two blocks handshake through global memory (impossible when blocks run sequentially).
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "123");
  uint32_t flag = 0, reply = 0;
  emu::B.rng = 7;
  emu::run_grid(2, 32, kSmem, [&] {
    if (threadIdx.x != 0) return;
    if (blockIdx.x == 0) {
      __atomic_store_n(&flag, 1u, __ATOMIC_SEQ_CST);
      while (__atomic_load_n(&reply, __ATOMIC_SEQ_CST) != 2u) emu::block_yield();
    } else {
      while (__atomic_load_n(&flag, __ATOMIC_SEQ_CST) != 1u) emu::block_yield();
      __atomic_store_n(&reply, 2u, __ATOMIC_SEQ_CST);
    }
  });
  check(flag == 1u && reply == 2u, "cooperative cross-block handshake failed");

  // 2. Dynamic shared memory, registered static __shared__, and __syncthreads_or stay isolated per active block.
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "3");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "99");
  uint32_t votes[6] = {};
  uint32_t* const ds = reinterpret_cast<uint32_t*>(shared);
  emu::B.rng = 19;
  emu::run_grid(6, 64, kSmem, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x;
    ds[t] = 1000u * b + t;
    s_reg[t] = 5000u * b + t;
    emu::block_yield();
    const int vote = __syncthreads_or((b & 1u) && t == 33);
    emu::block_yield();
    check(ds[t ^ 33u] == 1000u * b + (t ^ 33u), "dynamic shared leaked across interleaved blocks");
    check(s_reg[t ^ 33u] == 5000u * b + (t ^ 33u), "static shared leaked across interleaved blocks");
    if (t == 0) votes[b] = uint32_t(vote);
  });
  for (uint32_t b = 0; b < 6; ++b) check(votes[b] == (b & 1u), "syncthreads_or leaked across interleaved blocks");

  // 3. Deterministic reproducibility for a fixed (B.rng, switch seed).
  std::vector<uint32_t> trace_a, trace_b;
  for (int rep = 0; rep < 2; ++rep) {
    auto& tr = rep == 0 ? trace_a : trace_b;
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "3");
    set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "2026");
    emu::B.rng = 55;
    emu::run_grid(5, 64, 0, [&] {
      if (threadIdx.x == 0) tr.push_back(blockIdx.x * 10u + 1u);
      __syncthreads();
      emu::block_yield();
      if (threadIdx.x == 0) tr.push_back(blockIdx.x * 10u + 2u);
    });
  }
  check(trace_a.size() == 10 && trace_a == trace_b, "interleaved schedule not deterministic");
  bool saw_diff_trace = false;
  for (uint32_t sw = 1; sw <= 32 && !saw_diff_trace; ++sw) {
    std::vector<uint32_t> trace_c;
    const std::string ss = std::to_string(sw);
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "3");
    set_env("CUDA_EMU_BLOCK_SWITCH_SEED", ss.c_str());
    emu::B.rng = 55;
    emu::run_grid(5, 64, 0, [&] {
      if (threadIdx.x == 0) trace_c.push_back(blockIdx.x * 10u + 1u);
      __syncthreads();
      emu::block_yield();
      if (threadIdx.x == 0) trace_c.push_back(blockIdx.x * 10u + 2u);
    });
    saw_diff_trace = (trace_c != trace_a);
  }
  check(saw_diff_trace, "changing CUDA_EMU_BLOCK_SWITCH_SEED never altered interleaved trace");

  // 4. Exposes an unsynchronized global-memory state (1, 1) impossible sequentially.
  bool saw_both = false;
  for (uint32_t s = 1; s <= 32 && !saw_both; ++s) {
    uint32_t g[2] = {}, r[2] = {};
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
    const std::string ss = std::to_string(s);
    set_env("CUDA_EMU_BLOCK_SWITCH_SEED", ss.c_str());
    emu::B.rng = s;
    emu::run_grid(2, 32, 0, [&] {
      if (threadIdx.x == 0) g[blockIdx.x] = 1u;
      __syncthreads();
      if (threadIdx.x == 0) r[blockIdx.x] = g[blockIdx.x ^ 1u];
    });
    saw_both = (r[0] == 1u && r[1] == 1u);
  }
  check(saw_both, "interleaved blocks never exposed (1, 1) global-memory overlap");

  // 5. Interleaved cp.async keeps per-block pending sentinels and transferred bytes isolated.
  for (uint32_t b = 0; b < 4; ++b)
    for (uint32_t t = 0; t < 64; ++t)
      for (uint32_t j = 0; j < 4; ++j) cp_src[b][t][j] = 100000u * (b + 1u) + 100u * t + j;
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "77");
  emu::B.rng = 31;
  emu::run_grid(4, 64, kSmem, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x;
    emu::copy_async(ds + 4u * t, cp_src[b][t], 16);
    emu::copies_commit();
    emu::block_yield();
    check(ds[4u * t] == 0xA5A5A5A5u, "interleaved cp.async lost pending sentinel across yield");
    emu::copies_wait<0>();
    __syncthreads();
    for (uint32_t j = 0; j < 4; ++j)
      check(ds[4u * (t ^ 1u) + j] == cp_src[b][t ^ 1u][j], "interleaved cp.async corrupted peer data");
  });

  // 6. CUDA_EMU_BLOCK_ORDER combined with CUDA_EMU_ACTIVE_BLOCKS > 1 visits every block once deterministically.
  for (const char* ord : {"descending", "seeded:17"}) {
    set_env("CUDA_EMU_BLOCK_ORDER", ord);
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "3");
    set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "42");
    uint32_t visits[12] = {};
    emu::B.rng = 101;
    emu::run_grid(dim3(3, 2, 2), 32, 0, [&] {
      const uint32_t bid = blockIdx.x + 3u * blockIdx.y + 6u * blockIdx.z;
      if (threadIdx.x == 0u) ++visits[bid];
      emu::block_yield();
    });
    for (uint32_t b = 0; b < 12; ++b) check(visits[b] == 1u, "block_order + active_blocks skipped or duplicated a block");
  }
  set_env("CUDA_EMU_BLOCK_ORDER", nullptr);

  // 7. Reset env and verify boundary active_blocks values (1 and 64) run cleanly.
  // Refused-launch launch_count() checks live in tests/launch_count/refusal.cmake.
  set_env("CUDA_EMU_ACTIVE_BLOCKS", nullptr);
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", nullptr);
  emu::set_active_blocks(1);
  emu::run_grid(2, 32, 0, [] {});
  emu::set_active_blocks(64);
  emu::run_grid(2, 32, 0, [] {});
  emu::set_active_blocks(0);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 2) return 2;
  const std::string mode = argv[1];
  if (mode == "values") return values();
  if (mode == "active_blocks_zero") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "0");
    emu::run_grid(1, 32, 0, [] {});
    return 2;
  }
  if (mode == "active_blocks_high") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "65");
    emu::run_grid(1, 32, 0, [] {});
    return 2;
  }
  if (mode == "switch_seed_bad") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
    set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "abc");
    emu::run_grid(2, 32, 0, [] {});
    return 2;
  }
  if (mode == "shared_static_null") {
    emu::shared_static(nullptr, 16);
    return 2;
  }
  if (mode == "shared_static_zero") {
    emu::shared_static(s_reg, 0);
    return 2;
  }
  if (mode == "shared_static_overflow") {
    emu::shared_static(reinterpret_cast<void*>(UINTPTR_MAX - 3u), 16);
    return 2;
  }
  if (mode == "shared_static_overlap_smem") {
    emu::shared_static(shared + 16, 16);
    return 2;
  }
  if (mode == "shared_static_overlap_static") {
    emu::shared_static_clear();
    emu::shared_static(s_reg, sizeof s_reg);
    emu::shared_static(s_reg + 4, 16);
    return 2;
  }
  if (mode == "block_yield_host") {
    emu::block_yield();
    return 2;
  }
  if (mode == "set_active_blocks_high") {
    emu::set_active_blocks(65);
    return 2;
  }
  if (mode == "active_blocks_empty") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "");
    emu::run_grid(1, 32, 0, [] {});
    return 2;
  }
  if (mode == "switch_seed_empty") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
    set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "");
    emu::run_grid(2, 32, 0, [] {});
    return 2;
  }
  if (mode == "interleaved_barrier") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
    emu::run_grid(2, 64, 0, [] {
      if (threadIdx.x < 32) __syncthreads();
      else __syncthreads();
    });
    return 2;
  }
  if (mode == "interleaved_unwaited_copy") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
    emu::run_grid(2, 32, 128, [] {
      if (blockIdx.x == 1 && threadIdx.x == 0) {
        emu::copy_async(shared, cp_src[0][0], 16);
        emu::copies_commit();
      }
      emu::block_yield();
    });
    return 2;
  }
  if (mode == "interleaved_overrun") {
    set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
    emu::run_grid(2, 32, 128, [] {
      if (blockIdx.x == 0 && threadIdx.x == 0) shared[128] = 1;
      __syncthreads();
    });
    return 2;
  }
  return 2;
}
