// SPDX-License-Identifier: Apache-2.0
// EMU-LCX-MDSPAN-SUBMDSPAN-STRIDED-SLICE-CPU-01:
// cuda::std::strided_slice on a 2D padded layout_stride source, verifying exact
// static/dynamic result extents, scaled strides, mapping/handle/element backing offsets,
// untouched storage, a wrong-stride runtime control, and a wrong-static-extent control.
#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

#include <cstdio>

namespace {

constexpr size_t kBufLen = 104;
constexpr size_t kRows = 5, kCols = 6;
constexpr size_t kRowStride = 19, kColStride = 2;
constexpr size_t kMaxElems = 6;
constexpr size_t kOutWords = kBufLen + 6 + kMaxElems;  // 116 words

__host__ __device__ void run_submdspan_strided_slice(uint32_t* out) {
  uint32_t* buf = out;
  uint32_t* meta = out + kBufLen;

  for (size_t i = 0; i < kBufLen; ++i) {
    buf[i] = 0xF5000000u | static_cast<uint32_t>(i);
  }
  for (size_t i = 0; i < 6 + kMaxElems; ++i) {
    meta[i] = 0xFFFFFFFFu;
  }

  using ext_t = cuda::std::extents<size_t, kRows, kCols>;
  using map_t = cuda::std::layout_stride::mapping<ext_t>;
  using md_t = cuda::std::mdspan<uint32_t, ext_t, cuda::std::layout_stride>;

  map_t src_map(ext_t{}, cuda::std::array<size_t, 2>{kRowStride, kColStride});
  md_t src(buf, src_map);

  for (size_t r = 0; r < kRows; ++r) {
    for (size_t c = 0; c < kCols; ++c) {
      src.accessor().access(src.data_handle(), src.mapping()(r, c)) =
          0x8A000000u | (static_cast<uint32_t>(r) << 8) | static_cast<uint32_t>(c);
    }
  }

  const cuda::std::strided_slice<size_t, size_t, size_t> s0{1, 4, 2};
#ifdef FAULT_WRONG_STRIDE
  const cuda::std::strided_slice<size_t, size_t, size_t> s1{1, 5, 3};
#else
  const cuda::std::strided_slice<size_t, size_t, size_t> s1{1, 5, 2};
#endif

  auto mr = cuda::std::submdspan_mapping(src.mapping(), s0, s1);
  auto sub = cuda::std::submdspan(src, s0, s1);

#ifdef FAULT_WRONG_STATIC_EXTENT
  static_assert(decltype(sub)::static_extent(0) == 2, "deliberate wrong static extent");
#else
  static_assert(decltype(sub)::static_extent(0) == cuda::std::dynamic_extent,
                "runtime strided_slice must yield dynamic_extent");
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
      if (pos < 6 + kMaxElems) {
        meta[pos++] = static_cast<uint32_t>(p - buf);
      }
    }
  }
}

}  // namespace

#ifndef __CUDACC__
int main() {
  uint32_t out[kOutWords]{};
  run_submdspan_strided_slice(out);
  if (std::fwrite(out, sizeof(uint32_t), kOutWords, stdout) != kOutWords) {
    return 1;
  }
  return 0;
}
#endif
