// SPDX-License-Identifier: Apache-2.0
// EMU-LCX-MDSPAN-SUBMDSPAN-FULL-EXTENT-CPU-01:
// Padded layout_stride cuda::std::submdspan with one full_extent axis and one
// nonzero-start range [2, 5), verifying exact preserved static extent, strides,
// mapping/handle/element backing offsets, untouched storage, a wrong-start control,
// and a wrong-static-extent compile control.
#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>
#include <cuda/std/utility>

#include <cstdio>

namespace {

constexpr size_t kBufLen = 64;
constexpr size_t kRows = 3, kCols = 5;
constexpr size_t kRowStride = 17, kColStride = 2;
constexpr size_t kOutWords = kBufLen + 2 + 2 + 1 + 1 + 9;  // 79 words

__host__ __device__ void run_submdspan_full_extent(uint32_t* out) {
  uint32_t* buf = out;
  uint32_t* meta = out + kBufLen;

  for (size_t i = 0; i < kBufLen; ++i) {
    buf[i] = 0xE5000000u | static_cast<uint32_t>(i);
  }

  using ext_t = cuda::std::extents<size_t, kRows, kCols>;
  using map_t = cuda::std::layout_stride::mapping<ext_t>;
  using md_t = cuda::std::mdspan<uint32_t, ext_t, cuda::std::layout_stride>;

  map_t src_map(ext_t{}, cuda::std::array<size_t, 2>{kRowStride, kColStride});
  md_t src(buf, src_map);

  for (size_t r = 0; r < kRows; ++r) {
    for (size_t c = 0; c < kCols; ++c) {
      src.accessor().access(src.data_handle(), src.mapping()(r, c)) =
          0x7A000000u | (static_cast<uint32_t>(r) << 8) | static_cast<uint32_t>(c);
    }
  }

#ifdef FAULT_WRONG_START
  const cuda::std::pair<size_t, size_t> col_range{1, 4};
#else
  const cuda::std::pair<size_t, size_t> col_range{2, 5};
#endif

  auto mr = cuda::std::submdspan_mapping(src.mapping(), cuda::std::full_extent, col_range);
  auto sub = cuda::std::submdspan(src, cuda::std::full_extent, col_range);

#ifdef FAULT_WRONG_STATIC_EXTENT
  static_assert(decltype(sub)::static_extent(0) == 2, "deliberate wrong static extent");
#else
  static_assert(decltype(sub)::static_extent(0) == kRows, "full_extent must preserve static extent 3");
#endif

  meta[0] = static_cast<uint32_t>(sub.extent(0));
  meta[1] = static_cast<uint32_t>(sub.extent(1));
  meta[2] = static_cast<uint32_t>(sub.stride(0));
  meta[3] = static_cast<uint32_t>(sub.stride(1));
  meta[4] = static_cast<uint32_t>(mr.offset);
  meta[5] = static_cast<uint32_t>(sub.data_handle() - buf);

  size_t pos = 6;
  for (size_t r = 0; r < sub.extent(0); ++r) {
    for (size_t c = 0; c < sub.extent(1); ++c) {
      uint32_t* p = &sub.accessor().access(sub.data_handle(), sub.mapping()(r, c));
      *p += 0x00100000u;
      meta[pos++] = static_cast<uint32_t>(p - buf);
    }
  }
}

}  // namespace

#ifndef __CUDACC__
int main() {
  uint32_t out[kOutWords]{};
  run_submdspan_full_extent(out);
  if (std::fwrite(out, sizeof(uint32_t), kOutWords, stdout) != kOutWords) {
    return 1;
  }
  return 0;
}
#endif
