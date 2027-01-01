// SPDX-License-Identifier: Apache-2.0
// CPU emulator fixture for CUDA 13.5 <cuda/std/__simd_> (cuda::std::simd).
// `values` emits binary per-case outputs for bit-exact comparison against GB10 golden.txt.
// Default mode verifies fixed-size type traits and lane-equality invariants.
#include "api.h"
#include "cases.h"
#include "cuda_builtins.h"
#include <cuda/std/type_traits>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

namespace simd = cuda::std::simd;

namespace {

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "libcudacxx_simd: %s\n", what);
  fflush(stderr);
  _exit(1);
}

void check_type_invariants() {
  static_assert(simd::vec<int>::size() == 1, "native<int> is fixed_size<1>");
  static_assert(simd::vec<float>::size() == 1, "native<float> is fixed_size<1>");
  static_assert(simd::vec<int8_t, 16>::size() == 16);
  static_assert(simd::vec<uint8_t, 4>::size() == 4);
  static_assert(simd::vec<int16_t, 8>::size() == 8);
  static_assert(simd::vec<uint16_t, 2>::size() == 2);
  static_assert(simd::vec<int32_t, 3>::size() == 3);
  static_assert(simd::vec<uint32_t, 4>::size() == 4);
  static_assert(simd::vec<int64_t, 2>::size() == 2);
  static_assert(simd::vec<uint64_t, 4>::size() == 4);
  static_assert(simd::vec<float, 4>::size() == 4);
  static_assert(simd::vec<double, 2>::size() == 2);
  static_assert(simd::vec<cuda::std::complex<float>, 2>::size() == 2);
  static_assert(cuda::std::is_same_v<simd::rebind_t<float, simd::vec<int, 4>>, simd::vec<float, 4>>);
  static_assert(cuda::std::is_same_v<simd::resize_t<8, simd::vec<int, 4>>, simd::vec<int, 8>>);
  static_assert(cuda::std::is_same_v<simd::resize_t<8, simd::mask<int, 4>>, simd::mask<int, 8>>);
}

}  // namespace

alignas(128) static uint8_t shared_mem[4096];

int main(int argc, char** argv) {
  const bool emit_values = (argc == 2 && strcmp(argv[1], "values") == 0);
  uint64_t lane0[simd_cases::kTotalWords] = {};
  uint64_t lane31[simd_cases::kTotalWords] = {};

  emu::shared_region(shared_mem, sizeof shared_mem);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0) {
      check_type_invariants();
      simd_cases::run_all(lane0);
    }
    if (threadIdx.x == 31) {
      simd_cases::run_all(lane31);
    }
  });

  if (memcmp(lane0, lane31, sizeof lane0) != 0) fail("lane 0 and lane 31 diverged");

  if (emit_values) {
    uint32_t offset = 0;
    for (uint32_t c = 0; c < simd_cases::kNumCases; ++c) {
      printf("%s %u\n", simd_cases::kCases[c].name, simd_cases::kCases[c].count);
      fwrite(lane0 + offset, sizeof(uint64_t), simd_cases::kCases[c].count, stdout);
      offset += simd_cases::kCases[c].count;
    }
    return 0;
  }

  puts("libcudacxx simd: all lane-value checks passed");
  return 0;
}
