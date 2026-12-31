// SPDX-License-Identifier: Apache-2.0
// CPU emulator fixture for CUDA 13.5 <cuda/std/linalg> mdspan adaptors.
// `values` emits binary per-case outputs for bit-exact comparison against GB10 golden.txt.
// Default mode verifies type-level invariants and exact small-vector/matrix assertions.
#include "api.h"
#include "cases.h"
#include "cuda_builtins.h"
#include <cuda/std/type_traits>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

namespace linalg = cuda::std::linalg;
using cuda::std::complex;
using cuda::std::default_accessor;
using cuda::std::dextents;
using cuda::std::dynamic_extent;
using cuda::std::extents;
using cuda::std::layout_left;
using cuda::std::layout_right;
using cuda::std::layout_stride;
using cuda::std::mdspan;

namespace {

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "libcudacxx_linalg: %s\n", what);
  fflush(stderr);
  _exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) fail(msg); } while (0)

void check_type_invariants() {
  int dummy_i[6] = {};
  float dummy_f[4] = {};
  complex<float> dummy_c[4] = {};

  mdspan<int, extents<int, 4>> im(dummy_i);
  static_assert(cuda::std::is_same_v<decltype(linalg::scaled(-4, im))::element_type, const int>);

  mdspan<float, extents<int, 4>> fm(dummy_f);
  static_assert(cuda::std::is_same_v<decltype(linalg::scaled(0.5, fm))::element_type, const double>);
  static_assert(cuda::std::is_same_v<decltype(linalg::conjugated(fm))::accessor_type, default_accessor<float>>);

  mdspan<complex<float>, extents<int, 4>> cm(dummy_c);
  auto cc = linalg::conjugated(cm);
  static_assert(cuda::std::is_same_v<decltype(cc)::accessor_type,
                                     linalg::conjugated_accessor<default_accessor<complex<float>>>>);
  static_assert(cuda::std::is_same_v<decltype(linalg::conjugated(cc))::accessor_type,
                                     default_accessor<complex<float>>>);

  mdspan<int, extents<int, 2, 3>, layout_right> A(dummy_i);
  auto AT = linalg::transposed(A);
  static_assert(cuda::std::is_same_v<decltype(AT)::layout_type, layout_left>);
  static_assert(decltype(AT)::static_extent(0) == 3 && decltype(AT)::static_extent(1) == 2);
  static_assert(cuda::std::is_same_v<decltype(linalg::transposed(AT))::layout_type, layout_right>);

  mdspan<int, extents<int, 2, dynamic_extent>, layout_right> Amix(dummy_i, 3);
  using AmixT = decltype(linalg::transposed(Amix));
  static_assert(AmixT::static_extent(0) == dynamic_extent && AmixT::static_extent(1) == 2);

  layout_right::mapping<extents<int, 2, 3>> rmap;
  linalg::layout_transpose<layout_right>::mapping<extents<int, 3, 2>> ltmap(rmap);
  CHECK(ltmap.stride(0) == 1 && ltmap.stride(1) == 3, "layout_transpose strides");
  CHECK(ltmap.is_unique() && ltmap.is_exhaustive() && ltmap.is_strided(), "layout_transpose properties");
}

}  // namespace

alignas(128) static uint8_t shared_mem[4096];

int main(int argc, char** argv) {
  const bool emit_values = (argc == 2 && strcmp(argv[1], "values") == 0);
  uint64_t lane0[linalg_cases::kTotalWords] = {};
  uint64_t lane31[linalg_cases::kTotalWords] = {};

  emu::shared_region(shared_mem, sizeof shared_mem);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0) {
      check_type_invariants();
      linalg_cases::run_all(lane0);
    }
    if (threadIdx.x == 31) {
      linalg_cases::run_all(lane31);
    }
  });

  if (memcmp(lane0, lane31, sizeof lane0) != 0) fail("lane 0 and lane 31 diverged");

  if (emit_values) {
    uint32_t offset = 0;
    for (uint32_t c = 0; c < linalg_cases::kNumCases; ++c) {
      printf("%s %u\n", linalg_cases::kCases[c].name, linalg_cases::kCases[c].count);
      fwrite(lane0 + offset, sizeof(uint64_t), linalg_cases::kCases[c].count, stdout);
      offset += linalg_cases::kCases[c].count;
    }
    return 0;
  }

  puts("libcudacxx linalg: all small-vector and matrix adaptor checks passed");
  return 0;
}
