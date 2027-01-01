// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/random> cuda::pcg64 constexpr compile-time vs. runtime parity,
// copy-ctor/copy-assign 128-bit state independence, and min/max/default_seed bounds.
// Compiled identically by nvcc 13.5 (-arch=sm_121a) for GB10 capture (gpuq job 775)
// and by g++ in the CPU emulator.
#ifndef CUDA_EMU_TEST_LIBCUDACXX_PCG_COPY_CASES_H
#define CUDA_EMU_TEST_LIBCUDACXX_PCG_COPY_CASES_H

#include <cuda/random>
#include <cuda/std/array>
#include <cuda/std/cstdint>

namespace pcg_constexpr_copy {

#ifdef __CUDACC__
#define PCG_COPY_HD __host__ __device__
#else
#define PCG_COPY_HD
#endif

constexpr uint32_t kConstexprWords = 32;
constexpr uint32_t kCopyAssignWords = 32;
constexpr uint32_t kTotalWords = kConstexprWords + kCopyAssignWords;  // 64

static_assert(cuda::pcg64::min() == 0ull, "pcg64::min() must be 0");
static_assert(cuda::pcg64::max() == UINT64_MAX, "pcg64::max() must be UINT64_MAX");
static_assert(cuda::pcg64::default_seed == 0xcafef00dd15ea5e5ull, "pcg64::default_seed mismatch");

PCG_COPY_HD constexpr cuda::std::array<uint64_t, kConstexprWords> eval_constexpr_sequence() noexcept {
  cuda::std::array<uint64_t, kConstexprWords> out{};
  uint32_t pos = 0;

  cuda::pcg64 a;
  for (uint32_t i = 0; i < 8; ++i) out[pos++] = a();

  a.seed(42ull);
  a.discard(12345ull);
  for (uint32_t i = 0; i < 8; ++i) out[pos++] = a();

  cuda::pcg64 b(a);
  cuda::pcg64 c(0ull);
  c = a;
  out[pos++] = (a == b && b == c) ? 1ull : 0ull;
  b.discard(1ull << 40);
  out[pos++] = (a != b) ? 1ull : 0ull;
  for (uint32_t i = 0; i < 6; ++i) out[pos++] = b();
  for (uint32_t i = 0; i < 8; ++i) out[pos++] = c();
  return out;
}

constexpr cuda::std::array<uint64_t, kConstexprWords> kCompileTimeWords = eval_constexpr_sequence();

PCG_COPY_HD inline void run_all(uint64_t* out) {
  const auto rt = eval_constexpr_sequence();
  uint32_t pos = 0;
  for (uint32_t i = 0; i < kConstexprWords; ++i) {
    out[pos++] = rt[i];
  }

  cuda::pcg64 src(0xdeadbeefull);
  src.discard(17ull);
  cuda::pcg64 copy_ctor(src);
  cuda::pcg64 copy_assign(999ull);
  copy_assign = src;

#ifdef CUDA_EMU_PCG_COPY_FAULT_WRONG_STATE
  (void)copy_ctor();
#endif

  out[pos++] = cuda::pcg64::min();
  out[pos++] = cuda::pcg64::max();
  out[pos++] = cuda::pcg64::default_seed;
  out[pos++] = (src == copy_ctor && src == copy_assign) ? 1ull : 0ull;

  src.discard(100ull);
  out[pos++] = (src != copy_ctor && copy_ctor == copy_assign) ? 1ull : 0ull;
  for (uint32_t i = 0; i < 8; ++i) out[pos++] = copy_ctor();
  for (uint32_t i = 0; i < 8; ++i) out[pos++] = copy_assign();
  for (uint32_t i = 0; i < 8; ++i) out[pos++] = src();
  out[pos++] = (copy_ctor == copy_assign) ? 1ull : 0ull;
  out[pos++] = (src != copy_ctor) ? 1ull : 0ull;
  out[pos++] = (copy_ctor() == copy_assign()) ? 1ull : 0ull;
}

}  // namespace pcg_constexpr_copy

#endif
