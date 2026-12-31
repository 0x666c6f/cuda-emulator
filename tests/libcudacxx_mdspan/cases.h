// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/mdspan> mixed static/dynamic extents, layout_right/layout_left/layout_stride offsets, and controls.
#pragma once

#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_MDSPAN_HD __host__ __device__
#else
#define CUDA_EMU_MDSPAN_HD
#endif

namespace mdspan_checks {

using MixExt = cuda::std::extents<cuda::std::size_t, 2, cuda::std::dynamic_extent, 3>;
using StaticExt = cuda::std::extents<cuda::std::size_t, 2, 4, 3>;
using DynExt3 = cuda::std::dextents<cuda::std::size_t, 3>;
using Rank0Ext = cuda::std::extents<cuda::std::size_t>;

using MdRight = cuda::std::mdspan<uint32_t, MixExt, cuda::std::layout_right>;
using MdLeft = cuda::std::mdspan<uint32_t, MixExt, cuda::std::layout_left>;
using MdStride = cuda::std::mdspan<uint32_t, MixExt, cuda::std::layout_stride>;
using ConstMdStride = cuda::std::mdspan<const uint32_t, MixExt, cuda::std::layout_stride>;
using ConstMdRight = cuda::std::mdspan<const uint32_t, MixExt, cuda::std::layout_right>;

// 1. Exact compile-time extent, layout, and mdspan signatures:
static_assert(MixExt::rank() == 3);
static_assert(MixExt::rank_dynamic() == 1);
static_assert(MixExt::static_extent(0) == 2);
static_assert(MixExt::static_extent(1) == cuda::std::dynamic_extent);
static_assert(MixExt::static_extent(2) == 3);
static_assert(Rank0Ext::rank() == 0);
static_assert(Rank0Ext::rank_dynamic() == 0);

static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<MdRight>()(0, 0, 0)), uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<ConstMdStride>()(0, 0, 0)), const uint32_t&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<MdStride::mapping_type>()(0, 0, 0)), cuda::std::size_t>);
static_assert(cuda::std::is_convertible_v<MdStride, ConstMdStride>);
static_assert(!cuda::std::is_convertible_v<ConstMdRight, MdRight>);
static_assert(cuda::std::is_convertible_v<StaticExt, MixExt>);
static_assert(cuda::std::is_convertible_v<MixExt, DynExt3>);

// 2. Deliberately invalid compile-time controls:
#ifdef CUDA_EMU_MDSPAN_FAULT_MUTATE_CONST
CUDA_EMU_MDSPAN_HD inline void bad_mutate_const(ConstMdStride m) { m(0, 0, 0) = 1u; }
#endif

#ifdef CUDA_EMU_MDSPAN_FAULT_WRONG_RANK
CUDA_EMU_MDSPAN_HD inline uint32_t bad_rank_index(MdRight m) { return m(0, 1); }
#endif

#ifdef CUDA_EMU_MDSPAN_FAULT_DROP_CONST
CUDA_EMU_MDSPAN_HD inline MdRight bad_drop_const(ConstMdRight m) { return m; }
#endif

CUDA_EMU_MDSPAN_HD inline uint64_t eval_case(int idx) noexcept {
  uint32_t buf[160];
  for (uint32_t i = 0; i < 160; ++i) buf[i] = 1000u + i;
  const MixExt ext(4);  // 2 x 4 x 3

  switch (idx) {
    // Group 0: mixed_extents_and_right (0..7)
    case 0: return ext.extent(0) * 100ull + ext.extent(1) * 10ull + ext.extent(2);
    case 1: {
      MdRight m(buf, ext);
      return m.size() * 100ull + m.mapping().required_span_size() * 10ull + (m.empty() ? 1ull : 0ull);
    }
    case 2: {
      MdRight m(buf, ext);
      return m.stride(0) * 1000ull + m.stride(1) * 100ull + m.stride(2);
    }
    case 3: {
      MdRight m(buf, ext);
      return m.mapping()(1, 2, 1) * 10000ull + m(1, 2, 1);
    }
    case 4: {
      MdRight m(buf, ext);
      m(1, 3, 2) = 7777u;
      return static_cast<uint64_t>(&m(1, 3, 2) - m.data_handle()) * 10000ull + buf[23];
    }
    case 5: {
      MdRight m(buf, ext);
      const cuda::std::array<cuda::std::size_t, 3> idx_arr{1, 1, 2};
      return static_cast<uint64_t>(m[idx_arr]) * 100ull + m.mapping()(1, 1, 2);
    }
    case 6: {
      MdRight m(buf, ext);
      return (m.is_unique() ? 1ull : 0ull) + (m.is_exhaustive() ? 2ull : 0ull) + (m.is_strided() ? 4ull : 0ull);
    }
    case 7: {
      MdRight m(buf, 4);
      uint64_t acc = 0;
      for (cuda::std::size_t i = 0; i < m.extent(0); ++i)
        for (cuda::std::size_t j = 0; j < m.extent(1); ++j)
          for (cuda::std::size_t k = 0; k < m.extent(2); ++k)
            acc += m.mapping()(i, j, k);
      return acc;
    }

    // Group 1: layout_left_and_zero_dim (8..15)
    case 8: {
      MdLeft m(buf, ext);
      return m.stride(0) * 1000ull + m.stride(1) * 100ull + m.stride(2);
    }
    case 9: {
      MdLeft m(buf, ext);
      return m.mapping()(1, 2, 1) * 10000ull + m(1, 2, 1);
    }
    case 10: {
      MdLeft m(buf, ext);
      return m.mapping()(1, 3, 2) * 10000ull + m(1, 3, 2);
    }
    case 11: {
      MdLeft m(buf, ext);
      return (m.is_unique() ? 1ull : 0ull) + (m.is_exhaustive() ? 2ull : 0ull) + (m.is_strided() ? 4ull : 0ull);
    }
    case 12: {
      MdRight m(buf, MixExt(0));
      return m.size() * 100ull + m.mapping().required_span_size() * 10ull + (m.empty() ? 1ull : 0ull);
    }
    case 13: {
      MdLeft m(buf, MixExt(0));
      return m.size() * 100ull + m.mapping().required_span_size() * 10ull + (m.empty() ? 1ull : 0ull);
    }
    case 14: {
      cuda::std::mdspan<uint32_t, Rank0Ext> m(buf + 5);
      return m.rank() * 100000ull + m.size() * 10000ull + m();
    }
    case 15: {
      MdRight mr(buf, ext);
      MdLeft ml(buf, ext);
      return mr.mapping()(0, 1, 2) * 100ull + ml.mapping()(0, 1, 2);
    }

    // Group 2: layout_stride_noncontiguous (16..23)
    case 16: {
#ifdef CUDA_EMU_MDSPAN_FAULT_WRONG_STRIDE
      const cuda::std::array<cuda::std::size_t, 3> st{29, 7, 2};
#else
      const cuda::std::array<cuda::std::size_t, 3> st{30, 7, 2};
#endif
      const cuda::std::layout_stride::mapping<MixExt> mp(ext, st);
      MdStride m(buf, mp);
      return mp.required_span_size() * 1000000ull + mp(1, 2, 1) * 10000ull + m(1, 2, 1);
    }
    case 17: {
      const cuda::std::array<cuda::std::size_t, 3> st{30, 7, 2};
      const cuda::std::layout_stride::mapping<MixExt> mp(ext, st);
      return (mp.is_unique() ? 1ull : 0ull) + (mp.is_exhaustive() ? 2ull : 0ull) + (mp.is_strided() ? 4ull : 0ull);
    }
    case 18: {
      const cuda::std::array<cuda::std::size_t, 3> st{30, 7, 2};
      const cuda::std::layout_stride::mapping<MixExt> mp(ext, st);
      return mp.stride(0) * 1000ull + mp.stride(1) * 10ull + mp.stride(2);
    }
    case 19: {
      const cuda::std::array<cuda::std::size_t, 3> st{2, 10, 40};
      const cuda::std::layout_stride::mapping<MixExt> mp(ext, st);
      MdStride m(buf, mp);
      return mp.required_span_size() * 1000000ull + mp(1, 2, 2) * 10000ull + m(1, 2, 2);
    }
    case 20: {
      const cuda::std::layout_right::mapping<MixExt> mr(ext);
      const cuda::std::layout_stride::mapping<MixExt> ms(mr);
      return (ms.is_exhaustive() ? 1000ull : 0ull) + ms.stride(0) * 10ull + ms.stride(1);
    }
    case 21: {
      const cuda::std::layout_left::mapping<MixExt> ml(ext);
      const cuda::std::layout_stride::mapping<MixExt> ms(ml);
      return (ms.is_exhaustive() ? 1000ull : 0ull) + ms.stride(2) * 10ull + ms.stride(1);
    }
    case 22: {
      const cuda::std::array<cuda::std::size_t, 3> s1{30, 7, 2};
      const cuda::std::array<cuda::std::size_t, 3> s2{30, 8, 2};
      const cuda::std::layout_stride::mapping<MixExt> m1(ext, s1);
      const cuda::std::layout_stride::mapping<MixExt> m1b(ext, s1);
      const cuda::std::layout_stride::mapping<MixExt> m2(ext, s2);
      return (m1 == m1b ? 1ull : 0ull) + (m1 != m2 ? 2ull : 0ull) + (!(m1 == m2) ? 4ull : 0ull);
    }
    case 23: {
      const cuda::std::array<cuda::std::size_t, 3> st{30, 7, 2};
      const cuda::std::layout_stride::mapping<MixExt> mp(ext, st);
      MdStride m(buf, mp);
      m(1, 3, 2) = 8888u;
      return static_cast<uint64_t>(&m(1, 3, 2) - m.data_handle()) * 10000ull + buf[55];
    }

    // Group 3: const_and_conversions (24..31)
    case 24: {
      const cuda::std::array<cuda::std::size_t, 3> st{30, 7, 2};
      MdStride m(buf, cuda::std::layout_stride::mapping<MixExt>(ext, st));
      ConstMdStride cm = m;
      return cm(1, 1, 2) * 100ull + static_cast<uint64_t>(&cm(1, 1, 2) - cm.data_handle());
    }
    case 25: {
      cuda::std::mdspan<uint32_t, StaticExt> ms(buf);
      MdRight mm = ms;
      cuda::std::mdspan<uint32_t, DynExt3> md = mm;
      return md.extent(0) * 10000ull + md.extent(1) * 1000ull + md.extent(2) * 100ull + md.mapping()(1, 2, 1);
    }
    case 26: {
      MdRight m(buf, ext);
      ConstMdStride cs = m;
      return (cs.is_exhaustive() ? 100000ull : 0ull) + cs.mapping()(1, 2, 1) * 10000ull + cs(1, 2, 1);
    }
    case 27: {
      MdLeft m(buf, ext);
      ConstMdStride cs = m;
      return (cs.is_exhaustive() ? 100000ull : 0ull) + cs.mapping()(1, 2, 1) * 10000ull + cs(1, 2, 1);
    }
    case 28: {
      const cuda::std::array<cuda::std::size_t, 3> st{30, 7, 2};
      const cuda::std::layout_stride::mapping<MixExt> mp(MixExt(0), st);
      MdStride m(buf, mp);
      return m.size() * 100ull + mp.required_span_size() * 10ull + (m.empty() ? 1ull : 0ull);
    }
    case 29: {
      MdRight m(buf, ext);
      return (m.data_handle() == buf ? 1ull : 0ull) +
             (m.accessor().offset(m.data_handle(), 19) == buf + 19 ? 2ull : 0ull) +
             (m.accessor().access(m.data_handle(), 19) == 1019u ? 4ull : 0ull);
    }
    case 30: {
      const cuda::std::array<cuda::std::size_t, 3> st{30, 7, 2};
      MdStride m(buf, cuda::std::layout_stride::mapping<MixExt>(ext, st));
      uint64_t sum = 0;
      for (cuda::std::size_t i = 0; i < 2; ++i)
        for (cuda::std::size_t j = 0; j < 4; ++j)
          for (cuda::std::size_t k = 0; k < 3; ++k)
            sum += m.mapping()(i, j, k);
      return sum;
    }
    case 31: {
      const StaticExt se{};
      const MixExt me(se);
      const DynExt3 de(me);
      return (se == me ? 1ull : 0ull) + (me == de ? 2ull : 0ull) + (se == de ? 4ull : 0ull);
    }
  }
  return 0;
}

}  // namespace mdspan_checks
