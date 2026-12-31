// SPDX-License-Identifier: Apache-2.0
// EMU-LCX-MDSPAN-STRIDED-DYNAMIC-LAYOUT-LEFT-CPU-AUDIT:
// Dynamic-extents (dextents<size_t, 2>) layout_left source sliced on its
// noncontiguous axis (dim 1) with a dynamic nonunit-step strided_slice (step 3)
// while retaining its stride-1 axis (dim 0, full_extent).
// Verifies layout_left -> layout_stride demotion, dynamic extents [5, 3],
// strides [1, 15], mapping/handle/element backing offsets, 25/40 untouched
// backing words, wrong-axis and wrong-offset runtime controls, and
// wrong-layout compile control.
#include <cuda_runtime.h>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

#include <cstdio>

namespace {

constexpr size_t kRows = 5;
constexpr size_t kCols = 8;
constexpr size_t kBufLen = kRows * kCols;  // 40 words
constexpr size_t kMaxElems = 15;
constexpr size_t kOutWords = kBufLen + 7 + kMaxElems;  // 62 words

__host__ __device__ void run_dynamic_layout_left_submdspan(uint32_t* out) {
  uint32_t* buf = out;
  uint32_t* meta = out + kBufLen;

  for (size_t i = 0; i < 7 + kMaxElems; ++i) {
    meta[i] = 0xFFFFFFFFu;
  }

  using ext_t = cuda::std::dextents<size_t, 2>;
  using md_t = cuda::std::mdspan<uint32_t, ext_t, cuda::std::layout_left>;

  md_t src(buf, ext_t{kRows, kCols});
  for (size_t c = 0; c < kCols; ++c) {
    for (size_t r = 0; r < kRows; ++r) {
      src.accessor().access(src.data_handle(), src.mapping()(r, c)) =
          0xE3000000u | (static_cast<uint32_t>(r) << 8) | static_cast<uint32_t>(c);
    }
  }

#ifdef FAULT_WRONG_AXIS
  const cuda::std::strided_slice<size_t, size_t, size_t> bad_row_slice{1, 4, 2};
  auto mr = cuda::std::submdspan_mapping(src.mapping(), bad_row_slice, cuda::std::full_extent);
  auto sub = cuda::std::submdspan(src, bad_row_slice, cuda::std::full_extent);
#else
#ifdef FAULT_WRONG_OFFSET
  const cuda::std::strided_slice<size_t, size_t, size_t> col_slice{2, 6, 3};
#else
  const cuda::std::strided_slice<size_t, size_t, size_t> col_slice{1, 7, 3};
#endif
  auto mr = cuda::std::submdspan_mapping(src.mapping(), cuda::std::full_extent, col_slice);
  auto sub = cuda::std::submdspan(src, cuda::std::full_extent, col_slice);
#endif

#ifdef FAULT_WRONG_LAYOUT
  static_assert(cuda::std::is_same_v<decltype(sub)::layout_type, cuda::std::layout_left>,
                "deliberate wrong layout_type");
#else
  static_assert(cuda::std::is_same_v<decltype(sub)::layout_type, cuda::std::layout_stride>,
                "nonunit strided_slice on dim 1 must demote layout_left to layout_stride");
#endif
  static_assert(decltype(sub)::rank() == 2);
  static_assert(decltype(sub)::static_extent(0) == cuda::std::dynamic_extent);
  static_assert(decltype(sub)::static_extent(1) == cuda::std::dynamic_extent);

  meta[0] = static_cast<uint32_t>(sub.extent(0));
  meta[1] = static_cast<uint32_t>(sub.extent(1));
  meta[2] = static_cast<uint32_t>(sub.stride(0));
  meta[3] = static_cast<uint32_t>(sub.stride(1));
  meta[4] = static_cast<uint32_t>(mr.offset);
  meta[5] = static_cast<uint32_t>(sub.data_handle() - buf);
  meta[6] = static_cast<uint32_t>(sub.size());

  size_t pos = 7;
  for (size_t c = 0; c < sub.extent(1); ++c) {
    for (size_t r = 0; r < sub.extent(0); ++r) {
      uint32_t* p = &sub.accessor().access(sub.data_handle(), sub.mapping()(r, c));
      *p += 0x00100000u;
      if (pos < 7 + kMaxElems) {
        meta[pos++] = static_cast<uint32_t>(p - buf);
      }
    }
  }
}

}  // namespace

#ifndef __CUDACC__
int main() {
  uint32_t out[kOutWords]{};
  run_dynamic_layout_left_submdspan(out);
  if (std::fwrite(out, sizeof(uint32_t), kOutWords, stdout) != kOutWords) {
    return 1;
  }
  return 0;
}
#endif
