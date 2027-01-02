// SPDX-License-Identifier: Apache-2.0
// Shared fixed-size SIMD cases for CUDA 13.5 <cuda/std/__simd_> (cuda::std::simd).
// Compiled identically by nvcc 13.5 (-arch=sm_121a) for GB10 capture and by g++ in the CPU emulator.
#ifndef CUDA_EMU_TEST_LIBCUDACXX_SIMD_CASES_H
#define CUDA_EMU_TEST_LIBCUDACXX_SIMD_CASES_H

#include <cuda/std/__simd_>
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/span>
#include <string.h>

namespace simd_cases {

#ifdef __CUDACC__
#define SIMD_HD __host__ __device__
#else
#define SIMD_HD
#endif

namespace simd = cuda::std::simd;

SIMD_HD inline uint64_t fbits(float x) {
  uint32_t u = 0;
  memcpy(&u, &x, 4);
  return u;
}

SIMD_HD inline uint64_t cbits(cuda::std::complex<float> z) {
  return (fbits(z.imag()) << 32) | fbits(z.real());
}

struct SeqGen {
  int base;
  int step;
  bool allow_fault;
  SIMD_HD constexpr int operator()(int i) const {
#ifdef CUDA_EMU_SIMD_FAULT_LANE
    if (allow_fault) {
      if (i == 0) i = 1;
      else if (i == 1) i = 0;
    }
#endif
    return base + i * step;
  }
};

struct EvenMaskGen {
  SIMD_HD constexpr bool operator()(int i) const { return (i % 2) == 0; }
};

struct Rev8 { SIMD_HD constexpr int operator()(int i) const { return 7 - i; } };
struct Rot8 { SIMD_HD constexpr int operator()(int i) const { return (i + 1) % 8; } };
struct Bcast2 { SIMD_HD constexpr int operator()(int) const { return 2; } };

struct CaseSpec {
  const char* name;
  uint32_t count;
};

constexpr CaseSpec kCases[] = {
    {"fixed_size_types", 14},
    {"lane_order_and_memory", 76},
    {"masks_and_reductions", 31},
    {"float_specials_and_math", 13},
};
constexpr uint32_t kNumCases = sizeof(kCases) / sizeof(kCases[0]);
constexpr uint32_t kTotalWords = 14 + 76 + 31 + 13;

SIMD_HD inline void run_all(uint64_t* out) {
  uint32_t pos = 0;

  // 0. fixed_size_types (14 words): uint8_t wrap add, int16_t min/max, complex<float> mul
  {
    simd::vec<uint8_t, 4> u8a(uint8_t{250}), u8b(uint8_t{10});
    auto u8s = u8a + u8b;
    for (int i = 0; i < 4; ++i) out[pos++] = u8s[i];

    simd::vec<int16_t, 4> i16a(int16_t{-10}), i16b(int16_t{7});
    auto i16m = simd::min(i16a, i16b);
    auto i16x = simd::max(i16a, i16b);
    for (int i = 0; i < 4; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(i16m[i]));
    for (int i = 0; i < 4; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(i16x[i]));

    simd::vec<cuda::std::complex<float>, 2> z1(cuda::std::complex<float>(1.0f, 2.0f));
    simd::vec<cuda::std::complex<float>, 2> z2(cuda::std::complex<float>(3.0f, -1.0f));
    auto zp = z1 * z2;
    for (int i = 0; i < 2; ++i) out[pos++] = cbits(zp[i]);
  }

  // 1. lane_order_and_memory (76 words): generator, unchecked load/store w/ guards,
  //    partial load/store (span & masked), permute (rev, rot, bcast), cat, chunk
  {
    simd::vec<int, 8> v(SeqGen{100, 7, true});
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(v[i]));

    constexpr int kGuardVal = 0x5A5A5A5A;
    cuda::std::array<int, 12> src{};
    cuda::std::array<int, 12> dst{};
    for (int i = 0; i < 12; ++i) {
      src[i] = (i < 2 || i >= 10) ? kGuardVal : (1000 + (i - 2) * 13);
      dst[i] = kGuardVal;
    }
    auto loaded = simd::unchecked_load<simd::vec<int, 8>>(cuda::std::span<const int>(src.data() + 2, 8));
    simd::unchecked_store(loaded, cuda::std::span<int>(dst.data() + 2, 8));
    for (int i = 0; i < 12; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(dst[i]));

    cuda::std::array<int, 5> short_src{10, 20, 30, 40, 50};
    auto pl = simd::partial_load<simd::vec<int, 8>>(cuda::std::span<const int>(short_src.data(), 5));
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(pl[i]));

    cuda::std::array<int, 8> masked_dst{7, 7, 7, 7, 7, 7, 7, 7};
    simd::mask<int, 8> even_mask(EvenMaskGen{});
    simd::partial_store(loaded, cuda::std::span<int>(masked_dst.data(), 8), even_mask);
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(masked_dst[i]));

    auto rev = simd::permute(v, Rev8{});
    auto rot = simd::permute(v, Rot8{});
    auto bcast = simd::permute(v, Bcast2{});
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(rev[i]));
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(rot[i]));
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(bcast[i]));

    simd::vec<int, 4> lo(SeqGen{1, 1, false});
    simd::vec<int, 4> hi(SeqGen{5, 1, false});
    auto joined = simd::cat(lo, hi);
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(joined[i]));
    auto parts = simd::chunk<4>(joined);
    for (int i = 0; i < 4; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(parts[0][i]));
    for (int i = 0; i < 4; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(parts[1][i]));
  }

  // 2. masks_and_reductions (31 words)
  {
    simd::vec<int, 8> a(SeqGen{0, 1, false});
    simd::vec<int, 8> b(3);
    auto gt = (a > b);
    auto even = ((a & simd::vec<int, 8>(1)) == simd::vec<int, 8>(0));
    auto both = gt && even;
    auto either = gt || even;
    auto inv = !gt;

    out[pos++] = gt.to_ullong();
    out[pos++] = even.to_ullong();
    out[pos++] = both.to_ullong();
    out[pos++] = either.to_ullong();
    out[pos++] = inv.to_ullong();
    out[pos++] = gt.to_bitset().count();
    out[pos++] = simd::all_of(gt) ? 1ull : 0ull;
    out[pos++] = simd::any_of(gt) ? 1ull : 0ull;
    out[pos++] = simd::none_of(gt) ? 1ull : 0ull;
    out[pos++] = static_cast<uint64_t>(simd::reduce_count(both));
    out[pos++] = static_cast<uint64_t>(simd::reduce_min_index(both));
    out[pos++] = static_cast<uint64_t>(simd::reduce_max_index(both));
    out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(simd::reduce(a)));
    out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(simd::reduce_min(a)));
    out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(simd::reduce_max(a)));

    auto blended = simd::select(both, simd::vec<int, 8>(99), a);
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(blended[i]));

    auto clamped = simd::clamp(a, simd::vec<int, 8>(2), simd::vec<int, 8>(5));
    for (int i = 0; i < 8; ++i) out[pos++] = static_cast<uint64_t>(static_cast<int64_t>(clamped[i]));
  }

  // 3. float_specials_and_math (13 words): NaN comparisons, -0.0f bits, copysign, sqrt
  {
    const float qnan = cuda::std::numeric_limits<float>::quiet_NaN();
    const float inf = cuda::std::numeric_limits<float>::infinity();
    cuda::std::array<float, 4> in{-0.0f, +0.0f, qnan, -inf};
    auto v = simd::unchecked_load<simd::vec<float, 4>>(cuda::std::span<const float>(in.data(), 4));

    out[pos++] = (v == v).to_ullong();
    out[pos++] = (v != v).to_ullong();
    out[pos++] = (v == simd::vec<float, 4>(0.0f)).to_ullong();
    out[pos++] = fbits(v[0]);
    out[pos++] = fbits(v[1]);

    auto cs = simd::copysign(simd::vec<float, 4>(4.0f), v);
    for (int i = 0; i < 4; ++i) out[pos++] = fbits(cs[i]);

    cuda::std::array<float, 4> sq_in{0.0f, 1.0f, 4.0f, 9.0f};
    auto sq = simd::sqrt(simd::unchecked_load<simd::vec<float, 4>>(cuda::std::span<const float>(sq_in.data(), 4)));
    for (int i = 0; i < 4; ++i) out[pos++] = fbits(sq[i]);
  }
}

}  // namespace simd_cases

#endif
