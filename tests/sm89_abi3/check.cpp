// SPDX-License-Identifier: Apache-2.0
// Replays clean RTX 4060 Ti (sm_89, CUDA 13.5) ABI 3 scenarios against recorded outputs in sm89.txt.
#include "api.h"
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#include "cuda_builtins.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kSmem = 2048;
alignas(128) uint8_t shared[kSmem + 4096];
alignas(16) uint32_t cp_src[512];
__shared__ uint32_t s_reg[64];
__shared__ uint32_t s_auto[64];
__shared__ uint32_t s_buf[64];

std::vector<uint32_t> read_hex(std::ifstream& in, const std::string& key, size_t words) {
  std::string line;
  if (!std::getline(in, line) || line.compare(0, key.size() + 1, key + " ") != 0) emu::stop("sm89.txt: unexpected key");
  const std::string hex = line.substr(key.size() + 1);
  if (hex.size() != words * 8) emu::stop("sm89.txt: unexpected word count");
  std::vector<uint32_t> out(words);
  for (size_t i = 0; i < words; ++i)
    out[i] = static_cast<uint32_t>(std::stoul(hex.substr(i * 8, 8), nullptr, 16));
  return out;
}

void expect_eq(const char* name, const std::vector<uint32_t>& got, const std::vector<uint32_t>& want) {
  if (got.size() != want.size()) {
    fprintf(stderr, "%s: size %zu != %zu\n", name, got.size(), want.size());
    exit(1);
  }
  for (size_t i = 0; i < want.size(); ++i) {
    if (got[i] != want[i]) {
      fprintf(stderr, "%s[%zu]: got 0x%08x != sm89 0x%08x\n", name, i, got[i], want[i]);
      exit(1);
    }
  }
}

void set_env(const char* k, const char* v) {
  if (v ? setenv(k, v, 1) : unsetenv(k)) exit(2);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ifstream in(argv[1]);
  if (!in) return fprintf(stderr, "cannot open %s\n", argv[1]), 2;

  const auto want_iso_dyn = read_hex(in, "iso_dyn", 384);
  const auto want_iso_stat = read_hex(in, "iso_stat", 384);
  const auto want_iso_votes = read_hex(in, "iso_votes", 6);
  const auto want_cp0 = read_hex(in, "cp_out0", 64);
  const auto want_cp1 = read_hex(in, "cp_out1", 64);
  const auto want_static_sw = read_hex(in, "static_sw", 64);
  const auto want_rounds = read_hex(in, "rounds", 64);
  const auto want_hs = read_hex(in, "handshake", 2);
  const auto want_ov = read_hex(in, "overlap_1000", 4);

  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  uint32_t* const ds = reinterpret_cast<uint32_t*>(shared);
  for (uint32_t i = 0; i < 512; ++i) cp_src[i] = 10000u + i;

  // 1. Isolation across 6 blocks (3 concurrent active slots).
  emu::shared_static_clear();
  emu::shared_static(s_reg, sizeof s_reg);
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "3");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "99");
  std::vector<uint32_t> got_dyn(384), got_stat(384), got_votes(6);
  emu::B.rng = 19;
  emu::run_grid(6, 64, 64 * 4, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x;
    ds[t] = 1000u * b + t;
    s_reg[t] = 5000u * b + t;
    const int vote = __syncthreads_or((b & 1u) && t == 33u);
    got_dyn[b * 64u + t] = ds[t ^ 33u];
    got_stat[b * 64u + t] = s_reg[t ^ 33u];
    if (t == 0u) got_votes[b] = static_cast<uint32_t>(vote);
  });
  expect_eq("iso_dyn", got_dyn, want_iso_dyn);
  expect_eq("iso_stat", got_stat, want_iso_stat);
  expect_eq("iso_votes", got_votes, want_iso_votes);

  // 2. cp.async wait_group<1> then wait_group<0>.
  emu::shared_static_clear();
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "1");
  std::vector<uint32_t> got_cp0(64), got_cp1(64);
  emu::B.rng = 11;
  emu::run_grid(1, 64, 512 * 4, [&] {
    const uint32_t t = threadIdx.x;
    emu::copy_async(ds + 4u * t, cp_src + 4u * t, 16);
    emu::copies_commit();
    emu::copy_async(ds + 4u * (t + 64u), cp_src + 4u * (t + 64u), 16);
    emu::copies_commit();
    emu::copies_wait<1>();
    __syncthreads();
    got_cp0[t] = ds[4u * (t ^ 1u)];
    emu::copies_wait<0>();
    __syncthreads();
    got_cp1[t] = ds[4u * ((t ^ 1u) + 64u)];
  });
  expect_eq("cp_out0", got_cp0, want_cp0);
  expect_eq("cp_out1", got_cp1, want_cp1);

  // 3. Static __shared__ ordered with __syncwarp().
  std::vector<uint32_t> got_sw(64);
  emu::B.rng = 23;
  emu::run_grid(1, 64, 0, [&] {
    const uint32_t t = threadIdx.x;
    s_auto[t] = t + 1u;
    __syncwarp();
    got_sw[t] = s_auto[t ^ 1u];
  });
  expect_eq("static_sw", got_sw, want_static_sw);

  // 4. Loop rounds combining __syncwarp(), __syncthreads(), and __syncthreads_or().
  std::vector<uint32_t> got_rd(64);
  emu::B.rng = 29;
  emu::run_grid(1, 64, 0, [&] {
    const uint32_t t = threadIdx.x;
    for (uint32_t r = 0; r < 3; ++r) {
      s_buf[t] = (r + 1u) * 100u + t;
      __syncwarp();
      const uint32_t a = s_buf[t ^ 1u];
      __syncthreads();
      const uint32_t b = s_buf[t ^ 33u];
      const int v = __syncthreads_or(t == 63u && r == 1u);
      if (r == 2u) got_rd[t] = a + b + static_cast<uint32_t>(v);
    }
  });
  expect_eq("rounds", got_rd, want_rounds);

  // 5. Two-block global-memory handshake (requires active_blocks >= 2).
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "123");
  uint32_t flag = 0, reply = 0;
  emu::B.rng = 7;
  emu::run_grid(2, 32, 0, [&] {
    if (threadIdx.x != 0u) return;
    if (blockIdx.x == 0u) {
      __atomic_store_n(&flag, 1u, __ATOMIC_SEQ_CST);
      while (__atomic_load_n(&reply, __ATOMIC_SEQ_CST) != 2u) emu::block_yield();
    } else {
      while (__atomic_load_n(&flag, __ATOMIC_SEQ_CST) != 1u) emu::block_yield();
      __atomic_store_n(&reply, 2u, __ATOMIC_SEQ_CST);
    }
  });
  expect_eq("handshake", {flag, reply}, want_hs);

  // 6. Real sm_89 silicon observed (1, 1) in 1000/1000 runs; verify emulator reproduces (1, 1).
  if (want_ov[0] == 0u) emu::stop("sm89.txt missing hardware (1, 1) overlap");
  bool saw_11 = false;
  for (uint32_t s = 1; s <= 32 && !saw_11; ++s) {
    uint32_t g[2] = {}, r[2] = {};
    const std::string ss = std::to_string(s);
    set_env("CUDA_EMU_BLOCK_SWITCH_SEED", ss.c_str());
    emu::B.rng = s;
    emu::run_grid(2, 32, 0, [&] {
      if (threadIdx.x == 0u) g[blockIdx.x] = 1u;
      __syncthreads();
      if (threadIdx.x == 0u) r[blockIdx.x] = g[blockIdx.x ^ 1u];
    });
    saw_11 = (r[0] == 1u && r[1] == 1u);
  }
  if (!saw_11) {
    fprintf(stderr, "overlap_1000: sm_89 recorded %u/1000 (1, 1), emulator saw none\n", want_ov[0]);
    return 1;
  }
  set_env("CUDA_EMU_ACTIVE_BLOCKS", nullptr);
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", nullptr);
  printf("sm89_abi3 clean parity PASS (0 diff across 6 scenarios, sm89 overlap (1,1)=%u/1000)\n", want_ov[0]);
  return 0;
}
