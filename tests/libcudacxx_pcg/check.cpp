// SPDX-License-Identifier: Apache-2.0
// CPU emulator fixture for CUDA 13.5 <cuda/random> PCG (cuda::pcg64 / cuda::pcg64_engine).
// `values` emits binary per-case outputs for bit-exact comparison against GB10 golden.txt.
// Default mode verifies independent PCG XSL RR 128/64 reference values and host stream I/O.
#include "api.h"
#include "cases.h"
#include "cuda_builtins.h"
#include <cuda/random>
#include <cuda/std/cstdint>
#include <sstream>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

namespace {

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "libcudacxx_pcg: %s\n", what);
  fflush(stderr);
  _exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) fail(msg); } while (0)

struct RefPcg64 {
  __uint128_t mul;
  __uint128_t inc;
  __uint128_t state;

  RefPcg64(uint64_t ahi, uint64_t alo, uint64_t chi, uint64_t clo, __uint128_t seed_val)
      : mul((__uint128_t(ahi) << 64) | alo), inc((__uint128_t(chi) << 64) | clo), state(0) {
    state = (seed_val + inc) * mul + inc;
  }

  uint64_t next() {
    state = state * mul + inc;
    const unsigned rot = static_cast<unsigned>(state >> 122);
    const uint64_t xored = static_cast<uint64_t>(state ^ (state >> 64));
    return rot == 0 ? xored : ((xored >> rot) | (xored << (64u - rot)));
  }
};

constexpr uint64_t kCHi = 6364136223846793005ull;
constexpr uint64_t kCLo = 1442695040888963407ull;
constexpr uint64_t kDefault10000th = 11135645891219275043ull;

void check_host_stream_roundtrip() {
  cuda::pcg64 e1(777ull);
  e1.discard(37);
  std::stringstream ss;
  ss << e1;
  cuda::pcg64 e2(0ull);
  ss >> e2;
  CHECK(e1 == e2, "stream roundtrip equality");
  for (int i = 0; i < 16; ++i) CHECK(e1() == e2(), "stream roundtrip draws");
}

void check_reference_invariants(const uint64_t* out) {
  static_assert(cuda::pcg64::min() == 0ull);
  static_assert(cuda::pcg64::max() == UINT64_MAX);
  static_assert(cuda::pcg64::default_seed == 0xcafef00dd15ea5e5ull);

  RefPcg64 ref(pcg_cases::kAHi, pcg_cases::kALo, kCHi, kCLo, cuda::pcg64::default_seed);
  for (uint32_t i = 0; i < 64; ++i) CHECK(out[i] == ref.next(), "default_first_64 reference mismatch");
  CHECK(out[64] == kDefault10000th && out[65] == kDefault10000th, "default 10000th value");
  CHECK(out[66] == 1ull && out[67] == 0ull, "default discard equality");
}

}  // namespace

alignas(128) static uint8_t shared_mem[4096];

int main(int argc, char** argv) {
  const bool emit_values = (argc == 2 && strcmp(argv[1], "values") == 0);
  uint64_t lane0[pcg_cases::kTotalWords] = {};
  uint64_t lane31[pcg_cases::kTotalWords] = {};

  emu::shared_region(shared_mem, sizeof shared_mem);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0) pcg_cases::run_all(lane0);
    if (threadIdx.x == 31) pcg_cases::run_all(lane31);
  });

  if (memcmp(lane0, lane31, sizeof lane0) != 0) fail("lane 0 and lane 31 diverged");

  if (emit_values) {
    uint32_t offset = 0;
    for (uint32_t c = 0; c < pcg_cases::kNumCases; ++c) {
      printf("%s %u\n", pcg_cases::kCases[c].name, pcg_cases::kCases[c].count);
      fwrite(lane0 + offset, sizeof(uint64_t), pcg_cases::kCases[c].count, stdout);
      offset += pcg_cases::kCases[c].count;
    }
    return 0;
  }

  check_host_stream_roundtrip();
  check_reference_invariants(lane0);
  puts("libcudacxx pcg: all seeded-output and state-transition checks passed");
  return 0;
}
