// SPDX-License-Identifier: Apache-2.0
// Shared seeded-output and state-transition cases for CUDA 13.5 <cuda/random> PCG (cuda::pcg64 / cuda::pcg64_engine).
// Compiled identically by nvcc 13.5 (-arch=sm_121a) for GB10 capture and by g++ in the CPU emulator.
#ifndef CUDA_EMU_TEST_LIBCUDACXX_PCG_CASES_H
#define CUDA_EMU_TEST_LIBCUDACXX_PCG_CASES_H

#include <cuda/random>
#include <cuda/std/cstdint>

namespace pcg_cases {

#ifdef __CUDACC__
#define PCG_HD __host__ __device__
#else
#define PCG_HD
#endif

constexpr uint64_t kAHi = 2549297995355413924ull;
constexpr uint64_t kALo = 4865540595714422341ull;
constexpr uint64_t kCustomCHi = 0x123456789abcdef0ull;
constexpr uint64_t kCustomCLo = 0x0fedcba987654321ull;
using CustomPcg = cuda::pcg64_engine<kAHi, kALo, kCustomCHi, kCustomCLo>;

struct FixedSeedSeq {
  uint32_t words[4];
  template <class It>
  PCG_HD void generate(It first, It last) {
    size_t i = 0;
    for (It p = first; p != last; ++p, ++i) *p = words[i % 4];
  }
};

struct CaseSpec {
  const char* name;
  uint32_t count;
};

constexpr CaseSpec kCases[] = {
    {"default_first_64", 64},
    {"default_10000th_and_discard", 4},
    {"explicit_seeds", 128},
    {"reseed_and_eq", 16},
    {"discard_transitions", 24},
    {"seed_sequence", 32},
    {"custom_engine", 64},
};
constexpr uint32_t kNumCases = sizeof(kCases) / sizeof(kCases[0]);
constexpr uint32_t kTotalWords = 64 + 4 + 128 + 16 + 24 + 32 + 64;

PCG_HD inline void run_all(uint64_t* out) {
  uint32_t pos = 0;

  // 0. default_first_64: first 64 draws from default-constructed cuda::pcg64
  {
    cuda::pcg64 eng;
    for (uint32_t i = 0; i < 64; ++i) out[pos++] = eng();
  }

  // 1. default_10000th_and_discard: 10000th value sequentially vs discard(9999) + equality
  {
    cuda::pcg64 seq;
    uint64_t v10000 = 0;
    for (uint32_t i = 0; i < 10000; ++i) v10000 = seq();
    cuda::pcg64 jumped;
    jumped.discard(9999);
    uint64_t vjump = jumped();
    out[pos++] = v10000;
    out[pos++] = vjump;
    out[pos++] = (jumped == seq) ? 1ull : 0ull;
    out[pos++] = (jumped != seq) ? 1ull : 0ull;
  }

  // 2. explicit_seeds: 32 draws each for seeds {0, 1, 42, UINT64_MAX}
  {
    uint64_t seeds[4] = {0ull, 1ull, 42ull, UINT64_MAX};
#ifdef CUDA_EMU_PCG_FAULT_CHANGED_SEED
    seeds[2] = 43ull;
#endif
    for (uint32_t s = 0; s < 4; ++s) {
      cuda::pcg64 eng(seeds[s]);
      for (uint32_t i = 0; i < 32; ++i) out[pos++] = eng();
    }
  }

  // 3. reseed_and_eq: state transitions across seed(), ctor(seed), and ==/!=
  {
    cuda::pcg64 a(42ull);
    cuda::pcg64 b;
    b.seed(42ull);
    out[pos++] = (a == b) ? 1ull : 0ull;
    out[pos++] = a();
    out[pos++] = (a != b) ? 1ull : 0ull;
    out[pos++] = b();
    out[pos++] = (a == b) ? 1ull : 0ull;
    a.seed();  // reset to default_seed
    cuda::pcg64 c;
    out[pos++] = (a == c) ? 1ull : 0ull;
    for (uint32_t i = 0; i < 10; ++i) out[pos++] = a();
  }

  // 4. discard_transitions: k in {0, 1, 2, 7, 63, 64, 1000, 9999} -> {seq_next, jump_next, eq}
  {
    const unsigned long long steps[8] = {0, 1, 2, 7, 63, 64, 1000, 9999};
    for (uint32_t s = 0; s < 8; ++s) {
      cuda::pcg64 a(12345ull);
      cuda::pcg64 b(12345ull);
      for (unsigned long long i = 0; i < steps[s]; ++i) (void)a();
      b.discard(steps[s]);
      uint64_t va = a();
      uint64_t vb = b();
      out[pos++] = va;
      out[pos++] = vb;
      out[pos++] = (a == b) ? 1ull : 0ull;
    }
  }

  // 5. seed_sequence: SeedSequence ctor + seed(seq)
  {
    FixedSeedSeq sseq{{0x11223344u, 0x55667788u, 0x99aabbccu, 0xddeeff00u}};
    cuda::pcg64 a(sseq);
    cuda::pcg64 b;
    b.seed(sseq);
    for (uint32_t i = 0; i < 16; ++i) out[pos++] = a();
    for (uint32_t i = 0; i < 16; ++i) out[pos++] = b();
  }

  // 6. custom_engine: CustomPcg with explicit seed, discard(17), and reseed
  {
    CustomPcg a(99ull);
    for (uint32_t i = 0; i < 32; ++i) out[pos++] = a();
    CustomPcg b(99ull);
    b.discard(17);
    for (uint32_t i = 0; i < 16; ++i) out[pos++] = b();
    b.seed(0xdeadbeefull);
    for (uint32_t i = 0; i < 16; ++i) out[pos++] = b();
  }
}

}  // namespace pcg_cases

#endif
