// SPDX-License-Identifier: Apache-2.0
// Replays extended RTX 4060 Ti (sm_89, CUDA 13.5) ABI 3 scenarios against sm89_ext.txt.
#include "api.h"
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#include "cuda_builtins.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kSmem = 4096;
alignas(128) uint8_t shared[kSmem + 4096];
alignas(16) uint32_t cp_src[6 * 64 * 4];
__shared__ uint32_t s_geom[1024];
__shared__ uint32_t s_g36[64];

std::vector<uint32_t> read_hex(std::ifstream& in, const std::string& key, size_t words) {
  std::string line;
  if (!std::getline(in, line) || line.compare(0, key.size() + 1, key + " ") != 0) emu::stop("sm89_ext.txt: unexpected key");
  const std::string hex = line.substr(key.size() + 1);
  if (hex.size() != words * 8) emu::stop("sm89_ext.txt: unexpected word count");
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

  const auto want_cp_b6 = read_hex(in, "cp_multi_b6", 384);
  const auto want_cp_4b = read_hex(in, "cp_ca_4b", 128);
  const auto want_cp_8b = read_hex(in, "cp_ca_8b", 128);
  const auto want_g128 = read_hex(in, "geom_128", 256);
  const auto want_g128_v = read_hex(in, "geom_128_votes", 2);
  const auto want_g256 = read_hex(in, "geom_256", 512);
  const auto want_g256_v = read_hex(in, "geom_256_votes", 2);
  const auto want_g512 = read_hex(in, "geom_512", 1024);
  const auto want_g512_v = read_hex(in, "geom_512_votes", 2);
  const auto want_g1024 = read_hex(in, "geom_1024", 2048);
  const auto want_g1024_v = read_hex(in, "geom_1024_votes", 2);
  const auto want_g36 = read_hex(in, "grid36_atomic", 2);
  const auto want_ws = read_hex(in, "warp_scratch_multi", 256);

  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  uint32_t* const ds = reinterpret_cast<uint32_t*>(shared);
  for (uint32_t i = 0; i < 6 * 64 * 4; ++i) cp_src[i] = 20000u + i;

  // 1. Multi-block cp.async.cg 16 B (6 blocks, 3 active slots).
  emu::shared_static_clear();
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "3");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "41");
  std::vector<uint32_t> got_cp_b6(384);
  emu::B.rng = 17;
  emu::run_grid(6, 64, 64 * 4 * 4, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x;
    emu::copy_async(ds + 4u * t, cp_src + (b * 64u + t) * 4u, 16);
    emu::copies_commit();
    emu::block_yield();
    emu::copies_wait<0>();
    __syncthreads();
    got_cp_b6[b * 64u + t] = ds[4u * (t ^ 1u) + (t & 3u)];
  });
  expect_eq("cp_multi_b6", got_cp_b6, want_cp_b6);

  // 2. cp.async.ca 4 B and 8 B across 2 interleaved blocks.
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "53");
  std::vector<uint32_t> got_cp_4b(128), got_cp_8b(128);
  emu::B.rng = 29;
  emu::run_grid(2, 64, 64 * 4, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x;
    emu::copy_async(ds + t, cp_src + b * 64u + t, 4);
    emu::copies_commit();
    emu::block_yield();
    emu::copies_wait<0>();
    __syncthreads();
    got_cp_4b[b * 64u + t] = ds[t ^ 1u];
  });
  expect_eq("cp_ca_4b", got_cp_4b, want_cp_4b);

  emu::B.rng = 31;
  emu::run_grid(2, 64, 64 * 2 * 4, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x;
    emu::copy_async(ds + 2u * t, cp_src + (b * 64u + t) * 2u, 8);
    emu::copies_commit();
    emu::block_yield();
    emu::copies_wait<0>();
    __syncthreads();
    got_cp_8b[b * 64u + t] = ds[2u * (t ^ 1u) + (t & 1u)];
  });
  expect_eq("cp_ca_8b", got_cp_8b, want_cp_8b);

  // 3. Block-size sweep: 128, 256, 512, 1024 threads (2 interleaved blocks each).
  const auto check_geom = [&](const char* name, const char* vname, uint32_t n,
                              const std::vector<uint32_t>& wout, const std::vector<uint32_t>& wv) {
    emu::shared_static_clear();
    emu::shared_static(s_geom, sizeof s_geom);
    std::vector<uint32_t> gout(2 * n), gv(2);
    emu::B.rng = n + 7u;
    emu::run_grid(2, n, n * 4, [&] {
      const uint32_t b = blockIdx.x, t = threadIdx.x;
      uint32_t acc = 0u;
      for (uint32_t r = 0; r < 2u; ++r) {
        ds[t] = (r + 1u) * 10000u + b * n + t;
        s_geom[t] = (r + 1u) * 20000u + b * n + t;
        __syncwarp();
        const uint32_t a = ds[t ^ 1u];
        __syncthreads();
        const uint32_t c = s_geom[t ^ (n - 1u)];
        const int v = __syncthreads_or(b == 1u && r == 1u && t == n - 1u);
        acc += a + c + static_cast<uint32_t>(v);
        if (r == 1u && t == 0u) gv[b] = static_cast<uint32_t>(v);
        __syncthreads();
      }
      gout[b * n + t] = acc;
    });
    expect_eq(name, gout, wout);
    expect_eq(vname, gv, wv);
  };
  check_geom("geom_128", "geom_128_votes", 128, want_g128, want_g128_v);
  check_geom("geom_256", "geom_256_votes", 256, want_g256, want_g256_v);
  check_geom("geom_512", "geom_512_votes", 512, want_g512, want_g512_v);
  check_geom("geom_1024", "geom_1024_votes", 1024, want_g1024, want_g1024_v);

  // 4. grid=36 (> 34 SMs on sm_89 and > active_cap=4) with static __shared__ reduction + atomicAdd.
  emu::shared_static_clear();
  emu::shared_static(s_g36, sizeof s_g36);
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "4");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "3636");
  uint32_t counter = 0u, total_sum = 0u;
  uint32_t tickets[36] = {};
  emu::B.rng = 36;
  emu::run_grid(36, 64, 0, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x;
    s_g36[t] = b * 64u + t;
    __syncthreads();
    if (t == 0u) {
      tickets[b] = atomicAdd(&counter, 1u);
      uint32_t sum = 0u;
      for (uint32_t i = 0; i < 64u; ++i) sum += s_g36[i];
      atomicAdd(&total_sum, sum);
    }
  });
  expect_eq("grid36_atomic", {counter, total_sum}, want_g36);
  bool seen[36] = {};
  for (uint32_t b = 0; b < 36; ++b) {
    if (tickets[b] >= 36u || seen[tickets[b]]) emu::stop("grid36_atomic duplicate or out-of-range ticket");
    seen[tickets[b]] = true;
  }

  // 5. Per-warp scratch isolation across 4 blocks (2 active slots).
  emu::shared_static_clear();
  set_env("CUDA_EMU_ACTIVE_BLOCKS", "2");
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", "88");
  std::vector<uint32_t> got_ws(256);
  emu::B.rng = 88;
  emu::run_grid(4, 64, 64 * 4, [&] {
    const uint32_t b = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31u;
    uint32_t* ws = ds + w * 32u;
    emu::scratch_store(ws + l, b * 100u + w * 32u + l);
    __syncwarp();
    emu::block_yield();
    got_ws[b * 64u + t] = emu::scratch_load(ws + (l ^ 1u));
  });
  expect_eq("warp_scratch_multi", got_ws, want_ws);

  set_env("CUDA_EMU_ACTIVE_BLOCKS", nullptr);
  set_env("CUDA_EMU_BLOCK_SWITCH_SEED", nullptr);
  printf("sm89_abi3_ext clean parity PASS (0 diff across 13 recorded arrays)\n");
  return 0;
}
