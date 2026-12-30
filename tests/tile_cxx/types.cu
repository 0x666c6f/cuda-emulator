// SPDX-License-Identifier: Apache-2.0
// Which types and shapes go together, and what comes out. The answers of CUDA's own header are in types.txt, and this file prints those of the header that it is compiled with.
#ifndef __CUDACC__
#include <cuda_builtins.h>
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_tile.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>
namespace ct = cuda::tiles;

template <class T> constexpr const char* kName = "?";
#define TYPES(X) X(bool) X(char) X(signed char) X(unsigned char) X(short) X(unsigned short) X(int) X(unsigned int) X(long) X(unsigned long) X(long long) X(unsigned long long) X(__half) X(__nv_bfloat16) X(float) X(double)
#define X(T) template <> constexpr const char* kName<T> = #T;
TYPES(X)
#undef X
template <class E> using Four = ct::tile<E, ct::shape<4>>;
template <class T> void element() { printf("%s%s", kName<ct::tile_element_t<T>>, ct::scalar<T> ? "" : "[]"); }

template <class A, class B> void pair() {
  using TA = Four<A>;
  using TB = Four<B>;
  printf("%s, %s:", kName<A>, kName<B>);
  if constexpr (ct::arithmetic_tile_convertible<TA, TB>) printf(" "), element<ct::arithmetic_tile_conversion_t<TA, TB>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_convertible<TA, B>) printf(" "), element<ct::arithmetic_tile_conversion_t<TA, B>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_convertible<A, B>) printf(" "), element<ct::arithmetic_tile_conversion_t<A, B>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_comparable<TA, TB>) printf(" "), element<ct::arithmetic_tile_comparison_t<TA, TB>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_comparable<TA, B>) printf(" "), element<ct::arithmetic_tile_comparison_t<TA, B>>(); else printf(" -");
  printf(" %d%d%d%d\n", ct::tile_convertible_to<TA, TB>, ct::non_narrowing_tile_convertible_to<TA, TB>, std::is_convertible_v<TA, TB>, ct::non_narrowing_scalar_convertible_to<A, B>);
}
template <class A> void row() {
#define X(B) pair<A, B>();
  TYPES(X)
#undef X
}
template <class S> void show() {
  printf("<");
  for (size_t i = 0; i < S::rank(); ++i) printf("%s%zu", i ? "," : "", S::static_extent(i));
  printf(">");
}
template <class S, class T> void shapes() {
  show<S>(), show<T>();
  printf(" %d %d %d ", ct::shape_broadcast_compatible<S, T>, ct::shape_broadcastable_to<S, T>, ct::extractable_from<S, ct::tile<int, T>>);
  if constexpr (ct::shape_broadcast_compatible<S, T>) show<ct::shape_broadcast_t<S, T>>();
  puts("");
}
template <class S> void against() {
  shapes<S, ct::shape<>>(), shapes<S, ct::shape<1>>(), shapes<S, ct::shape<8>>(), shapes<S, ct::shape<4, 8>>(), shapes<S, ct::shape<4, 1>>(), shapes<S, ct::shape<2, 4, 8>>(), shapes<S, ct::shape<2, 1, 8>>(), shapes<S, ct::shape<8, 8, 8, 8>>();
}
int main() {
#define X(A) row<A>();
  TYPES(X)
#undef X
  against<ct::shape<>>(), against<ct::shape<1>>(), against<ct::shape<8>>(), against<ct::shape<4>>(), against<ct::shape<4, 8>>(), against<ct::shape<4, 1>>(), against<ct::shape<1, 8>>(), against<ct::shape<2, 4, 8>>(), against<ct::shape<1, 1, 1, 1>>();
  printf("%d%d%d%d%d\n", ct::tile_shape<ct::shape<3>>, ct::tile_shape<ct::shape<4096, 4096>>, ct::tile_shape<ct::shape<4096, 8192>>, ct::tile_shape<ct::extents<int, 4>>, ct::tile_shape<ct::shape<>>);
  using namespace ct::literals;
  const auto e = ct::extents(3_ic, 5u, 7);
  printf("%zu %zu %zu %d %u %u %u\n", e.rank(), e.rank_dynamic(), e.static_extent(0), e.static_extent(1) == ct::dynamic_extent, e.extent(0), e.extent(1), e.extent(2));
  const ct::layout_left::mapping<std::remove_cv_t<decltype(e)>> left(e);
  const ct::layout_right::mapping<std::remove_cv_t<decltype(e)>> right(e);
  for (int i = 0; i < 3; i++) printf("%u %u %zd %zd\n", left.stride(i), right.stride(i), ptrdiff_t(left.static_stride(i)), ptrdiff_t(right.static_stride(i)));
  printf("%d %d %d %d\n", (12_ic / 5_ic)(), (7_ic << 2_ic)(), (-3_ic)(), (~3_ic)());
  printf("%d %d\n", std::is_same_v<ct::tile_transpose_t<ct::tile<int, ct::shape<2, 4, 8>>>, ct::tile<int, ct::shape<4, 2, 8>>>, std::is_same_v<ct::reduction_result_t<ct::tile<int, ct::shape<2, 4, 8>>, 1>, ct::tile<int, ct::shape<2, 1, 8>>>);
}
