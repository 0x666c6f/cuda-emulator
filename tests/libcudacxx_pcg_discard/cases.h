// SPDX-License-Identifier: Apache-2.0
// High-bit 64-bit discard(z) (bits 20..63 up to UINT64_MAX) and split-jump additivity cases
// for CUDA 13.5 <cuda/random> cuda::pcg64. Compiled identically by nvcc 13.5 (-arch=sm_121a)
// for GB10 capture (gpuq job 755) and by g++ in the CPU emulator.
#ifndef CUDA_EMU_TEST_LIBCUDACXX_PCG_DISCARD_CASES_H
#define CUDA_EMU_TEST_LIBCUDACXX_PCG_DISCARD_CASES_H

#include <cuda/random>
#include <cuda/std/cstdint>

namespace pcg_large_discard {

#ifdef __CUDACC__
#define PCG_DISCARD_HD __host__ __device__
#else
#define PCG_DISCARD_HD
#endif

constexpr uint32_t kNumSeeds = 4;
constexpr uint32_t kNumJumps = 6;
constexpr uint32_t kDrawsPerJump = 4;
constexpr uint32_t kNumSplitCases = 4;
constexpr uint32_t kWordsPerSplit = 4;
constexpr uint32_t kLargeDiscardWords = kNumSeeds * kNumJumps * kDrawsPerJump;  // 96
constexpr uint32_t kSplitJumpWords = kNumSplitCases * kWordsPerSplit;          // 16
constexpr uint32_t kTotalWords = kLargeDiscardWords + kSplitJumpWords;         // 112

struct SplitPair {
  uint64_t seed;
  unsigned long long a;
  unsigned long long b;
};

PCG_DISCARD_HD inline void run_all(uint64_t* out) {
  const uint64_t kSeeds[kNumSeeds] = {
      cuda::pcg64::default_seed,
      0ull,
      0x0123456789abcdefull,
      UINT64_MAX,
  };
  const unsigned long long kLargeJumps[kNumJumps] = {
      (1ull << 20),
      (1ull << 32),
      (1ull << 40) + 777ull,
      (1ull << 52) + 0x12345ull,
      (1ull << 63) - 1ull,
      UINT64_MAX,
  };
  const SplitPair kSplitPairs[kNumSplitCases] = {
      {cuda::pcg64::default_seed, (1ull << 32) + 19ull, (1ull << 33) + 41ull},
      {0ull, (1ull << 48) - 7ull, (1ull << 47) + 13ull},
      {0x0123456789abcdefull, (1ull << 62), (1ull << 62) - 1ull},
      {UINT64_MAX, 0x7fffffffffffffffull, 0x8000000000000000ull},
  };

  uint32_t pos = 0;

  for (uint32_t s = 0; s < kNumSeeds; ++s) {
    for (uint32_t j = 0; j < kNumJumps; ++j) {
      cuda::pcg64 eng(kSeeds[s]);
      unsigned long long delta = kLargeJumps[j];
#ifdef CUDA_EMU_PCG_DISCARD_FAULT_WRONG_STATE
      if (s == 2 && j == 4) {
        delta -= 1ull;
      }
#endif
      eng.discard(delta);
      for (uint32_t d = 0; d < kDrawsPerJump; ++d) {
        out[pos++] = eng();
      }
    }
  }

  for (uint32_t c = 0; c < kNumSplitCases; ++c) {
    cuda::pcg64 split(kSplitPairs[c].seed);
    split.discard(kSplitPairs[c].a);
    split.discard(kSplitPairs[c].b);

    cuda::pcg64 combined(kSplitPairs[c].seed);
    unsigned long long sum = kSplitPairs[c].a + kSplitPairs[c].b;
#ifdef CUDA_EMU_PCG_DISCARD_FAULT_WRONG_STATE
    if (c == 3) {
      (void)combined();
    }
#endif
    combined.discard(sum);

    out[pos++] = (split == combined) ? 1ull : 0ull;
    out[pos++] = split();
    out[pos++] = combined();
    out[pos++] = (split == combined) ? 1ull : 0ull;
  }
}

}  // namespace pcg_large_discard

#endif
