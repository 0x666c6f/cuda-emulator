// SPDX-License-Identifier: Apache-2.0
// Shared small-vector and small-matrix cases for CUDA 13.5 <cuda/std/linalg> mdspan adaptors
// (scaled, conjugated, transposed, conjugate_transposed), including noncontiguous layout_stride indexing.
// Compiled identically by nvcc 13.5 (-arch=sm_121a) for GB10 capture and by g++ in the CPU emulator.
#ifndef CUDA_EMU_TEST_LIBCUDACXX_LINALG_CASES_H
#define CUDA_EMU_TEST_LIBCUDACXX_LINALG_CASES_H

#include <cuda/std/array>
#include <cuda/std/complex>
#include <cuda/std/cstdint>
#include <cuda/std/linalg>
#include <cuda/std/mdspan>
#include <string.h>

namespace linalg_cases {

#ifdef __CUDACC__
#define LINALG_HD __host__ __device__
#else
#define LINALG_HD
#endif

namespace linalg = cuda::std::linalg;
using cuda::std::complex;
using cuda::std::dextents;
using cuda::std::dynamic_extent;
using cuda::std::extents;
using cuda::std::layout_left;
using cuda::std::layout_right;
using cuda::std::layout_stride;
using cuda::std::mdspan;

LINALG_HD inline uint64_t fbits(float x) {
  uint32_t u = 0;
  memcpy(&u, &x, 4);
  return u;
}

LINALG_HD inline uint64_t dbits(double x) {
  uint64_t u = 0;
  memcpy(&u, &x, 8);
  return u;
}

LINALG_HD inline uint64_t cbits(complex<float> z) {
  return (fbits(z.imag()) << 32) | fbits(z.real());
}

struct CaseSpec {
  const char* name;
  uint32_t count;
};

constexpr CaseSpec kCases[] = {
    {"scaled_vectors", 23},
    {"conjugated_vectors", 24},
    {"transposed_matrices", 36},
    {"conjugate_transposed_matrices", 12},
};
constexpr uint32_t kNumCases = sizeof(kCases) / sizeof(kCases[0]);
constexpr uint32_t kTotalWords = 23 + 24 + 36 + 12;

LINALG_HD inline void run_all(uint64_t* out) {
  uint32_t pos = 0;

  // 0. scaled_vectors (23 words): int, nested int, float w/ signed zeros, mixed double*float,
  //    noncontiguous layout_stride float vector (stride 3), complex<float>
  {
    cuda::std::array<int, 4> iv{3, -5, 0, 11};
    mdspan<int, extents<int, 4>> im(iv.data());
    auto is = linalg::scaled(-4, im);
    auto inest = linalg::scaled(3, linalg::scaled(2, im));
    for (int i = 0; i < 4; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(is(i)));
    for (int i = 0; i < 4; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(inest(i)));

    cuda::std::array<float, 4> fv{1.5f, -2.25f, 0.0f, -0.0f};
    mdspan<float, extents<int, 4>> fm(fv.data());
    auto fs = linalg::scaled(-2.0f, fm);
    auto dm = linalg::scaled(0.5, fm);
    for (int i = 0; i < 4; ++i) out[pos++] = fbits(fs(i));
    for (int i = 0; i < 4; ++i) out[pos++] = dbits(dm(i));

    // Noncontiguous 1D vector with stride 3
    cuda::std::array<float, 12> sfv{1.0f, 99.0f, 99.0f, -2.0f, 99.0f, 99.0f, 3.5f, 99.0f, 99.0f, -0.0f, 99.0f, 99.0f};
    layout_stride::mapping<dextents<int, 1>> sv_map(dextents<int, 1>(4), cuda::std::array<int, 1>{3});
    mdspan<float, dextents<int, 1>, layout_stride> sv(sfv.data(), sv_map);
    auto ssv = linalg::scaled(-1.5f, sv);
    for (int i = 0; i < 4; ++i) out[pos++] = fbits(ssv(i));

    cuda::std::array<complex<float>, 3> cv{
        complex<float>(1.0f, 2.0f),
        complex<float>(-3.0f, 0.5f),
        complex<float>(0.0f, -4.0f),
    };
    mdspan<complex<float>, extents<int, 3>> cm(cv.data());
    auto cs = linalg::scaled(complex<float>(0.0f, 1.0f), cm);
    for (int i = 0; i < 3; ++i) out[pos++] = cbits(cs(i));
  }

  // 1. conjugated_vectors (24 words): real passthrough, complex conjugated, double conjugated,
  //    noncontiguous layout_stride complex vector (stride 2), scaled(conjugated), conjugated(scaled)
  {
    cuda::std::array<float, 4> rv{1.0f, -2.0f, 3.5f, -0.0f};
    mdspan<float, extents<int, 4>> rm(rv.data());
    auto rc = linalg::conjugated(rm);
    for (int i = 0; i < 4; ++i) out[pos++] = fbits(rc(i));

    cuda::std::array<complex<float>, 4> cv{
        complex<float>(1.0f, 2.0f),
        complex<float>(-3.0f, -4.5f),
        complex<float>(5.0f, 0.0f),
        complex<float>(0.0f, -0.0f),
    };
    mdspan<complex<float>, extents<int, 4>> cm(cv.data());
    auto cc = linalg::conjugated(cm);
    auto cc2 = linalg::conjugated(cc);
    for (int i = 0; i < 4; ++i) {
      complex<float> val = cc(i);
#ifdef CUDA_EMU_LINALG_FAULT_CONJ
      val = complex<float>(val.real(), -val.imag());
#endif
      out[pos++] = cbits(val);
    }
    for (int i = 0; i < 4; ++i) out[pos++] = cbits(cc2(i));

    // Noncontiguous 1D complex vector with stride 2
    cuda::std::array<complex<float>, 8> scv{
        complex<float>(2.0f, 3.0f),  complex<float>(9.0f, 9.0f),
        complex<float>(-4.0f, 1.5f), complex<float>(9.0f, 9.0f),
        complex<float>(0.0f, -5.0f), complex<float>(9.0f, 9.0f),
        complex<float>(7.0f, -0.0f), complex<float>(9.0f, 9.0f),
    };
    layout_stride::mapping<dextents<int, 1>> sc_map(dextents<int, 1>(4), cuda::std::array<int, 1>{2});
    mdspan<complex<float>, dextents<int, 1>, layout_stride> scm(scv.data(), sc_map);
    auto scc = linalg::conjugated(scm);
    for (int i = 0; i < 4; ++i) out[pos++] = cbits(scc(i));

    auto sc = linalg::scaled(2.0f, linalg::conjugated(cm));
    auto cs = linalg::conjugated(linalg::scaled(2.0f, cm));
    for (int i = 0; i < 4; ++i) out[pos++] = cbits(sc(i));
    for (int i = 0; i < 4; ++i) out[pos++] = cbits(cs(i));
  }

  // 2. transposed_matrices (36 words): layout_right->left, double transpose, layout_left->right,
  //    mixed extents, noncontiguous layout_stride (strides {6, 2}), layout_transpose::mapping offsets
  {
    cuda::std::array<int, 6> a_data{1, 2, 3, 4, 5, 6};
    mdspan<int, extents<int, 2, 3>, layout_right> A(a_data.data());
    auto AT = linalg::transposed(A);
    auto ATT = linalg::transposed(AT);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) out[pos++] = static_cast<uint64_t>(AT(j, i));
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 3; ++j) out[pos++] = static_cast<uint64_t>(ATT(i, j));

    mdspan<int, extents<int, 2, 3>, layout_left> AL(a_data.data());
    auto ALT = linalg::transposed(AL);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) out[pos++] = static_cast<uint64_t>(ALT(j, i));

    mdspan<int, extents<int, 2, dynamic_extent>, layout_right> Amix(a_data.data(), 3);
    auto AmixT = linalg::transposed(Amix);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) out[pos++] = static_cast<uint64_t>(AmixT(j, i));

    // Noncontiguous 2x3 matrix with strides {6, 2}
    cuda::std::array<int, 12> s_data{100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111};
#ifdef CUDA_EMU_LINALG_FAULT_WRONG_STRIDE
    layout_stride::mapping<dextents<int, 2>> smap(dextents<int, 2>(2, 3), cuda::std::array<int, 2>{5, 2});
#else
    layout_stride::mapping<dextents<int, 2>> smap(dextents<int, 2>(2, 3), cuda::std::array<int, 2>{6, 2});
#endif
    mdspan<int, dextents<int, 2>, layout_stride> As(s_data.data(), smap);
    auto AsT = linalg::transposed(As);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) out[pos++] = static_cast<uint64_t>(AsT(j, i));

    layout_right::mapping<extents<int, 2, 3>> rmap;
    linalg::layout_transpose<layout_right>::mapping<extents<int, 3, 2>> ltmap(rmap);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) out[pos++] = static_cast<uint64_t>(ltmap(j, i));
  }

  // 3. conjugate_transposed_matrices (12 words): 2x3 layout_right + 2x3 noncontiguous layout_stride (strides {5, 2})
  {
    cuda::std::array<complex<float>, 6> c_data{
        complex<float>(1, 10),  complex<float>(2, -20), complex<float>(3, 30),
        complex<float>(4, -40), complex<float>(5, 50),  complex<float>(6, -60),
    };
    mdspan<complex<float>, extents<int, 2, 3>, layout_right> C(c_data.data());
    auto CH = linalg::conjugate_transposed(C);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) out[pos++] = cbits(CH(j, i));

    cuda::std::array<complex<float>, 12> sc_data{
        complex<float>(10, 1), complex<float>(99, 99), complex<float>(20, -2), complex<float>(99, 99),
        complex<float>(30, 3), complex<float>(40, -4), complex<float>(99, 99), complex<float>(50, 5),
        complex<float>(99, 99), complex<float>(60, -6), complex<float>(99, 99), complex<float>(99, 99),
    };
    layout_stride::mapping<dextents<int, 2>> scmap(dextents<int, 2>(2, 3), cuda::std::array<int, 2>{5, 2});
    mdspan<complex<float>, dextents<int, 2>, layout_stride> Cs(sc_data.data(), scmap);
    auto CsH = linalg::conjugate_transposed(Cs);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) out[pos++] = cbits(CsH(j, i));
  }
}

}  // namespace linalg_cases

#endif
