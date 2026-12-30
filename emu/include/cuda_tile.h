// SPDX-License-Identifier: Apache-2.0
// In place of the toolkit's cuda_tile.h: CUDA Tile C++, kernels that work on whole tiles. Outside API 1. C++20.
// Launch with emu::run_tiles. docs/TILE_CXX.md says what is there, and tests/tile_cxx has the evidence. Each operator rounds: a product and a sum
// in one expression are not fused, which tileiras does. Write fma where the bits matter.
#ifndef __CUDA_TILE__
#define __CUDA_TILE__
#ifndef __cpp_concepts
#error "cuda_tile.h needs C++20: compile with -std=c++20"
#endif
#if !defined(CUDA_EMU_ENABLE_HALF_CLASSES) && !defined(CUDA_EMU_NVCC)  // __half would be a plain struct, and __half(1.5f) in C++20 the number with the word 1
#error "cuda_tile.h needs CUDA's FP16 classes: define CUDA_EMU_ENABLE_HALF_CLASSES for the whole build"
#endif

#include <array>
#include <concepts>
#include <stddef.h>
#include <stdint.h>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../half.h"
#include "../rounding.h"
#include "cuda_bf16.h"

#ifndef __tile__
#define __tile__
#define __tile_global__
#define __tile_builtin__
#endif
#define __applicable_tile_hints__(...)

namespace cuda::tiles {
using std::size_t;
using std::ptrdiff_t;
template <class T, class U> concept same_as = std::is_same_v<T, U>;
template <class T> concept integral = std::is_integral_v<std::remove_cv_t<T>>;

/* ---- numbers that are types ---- */

template <integral auto Value>
struct integral_constant {
  using type = integral_constant;
  using value_type = decltype(Value);
  static constexpr value_type value = Value;
  constexpr operator value_type() const noexcept { return Value; }
  constexpr value_type operator()() const noexcept { return Value; }
};
namespace detail {
template <char... Digits> consteval auto literal() {
  unsigned long long v = 0;
  for (const char c : {Digits...})
    if (c != '\'') v = v * 10 + unsigned(c - '0');
  return v;
}
}  // namespace detail
namespace literals {
template <char... Digits> constexpr auto operator""_ic() noexcept {
  constexpr unsigned long long v = detail::literal<Digits...>();
  if constexpr (v <= std::numeric_limits<int>::max()) return integral_constant<int(v)>{};
  else if constexpr (v <= std::numeric_limits<long>::max()) return integral_constant<long(v)>{};
  else return integral_constant<(long long)(v)>{};
}
}  // namespace literals
#define CUDA_EMU_TILE_CONSTANT(OP) \
  template <auto X, auto Y> constexpr integral_constant<(X OP Y)> operator OP(integral_constant<X>, integral_constant<Y>) noexcept { return {}; }
CUDA_EMU_TILE_CONSTANT(+) CUDA_EMU_TILE_CONSTANT(-) CUDA_EMU_TILE_CONSTANT(*) CUDA_EMU_TILE_CONSTANT(/) CUDA_EMU_TILE_CONSTANT(%)
CUDA_EMU_TILE_CONSTANT(&) CUDA_EMU_TILE_CONSTANT(|) CUDA_EMU_TILE_CONSTANT(^) CUDA_EMU_TILE_CONSTANT(<<) CUDA_EMU_TILE_CONSTANT(>>)
#undef CUDA_EMU_TILE_CONSTANT
template <auto X> constexpr integral_constant<~X> operator~(integral_constant<X>) noexcept { return {}; }
template <auto X> constexpr integral_constant<+X> operator+(integral_constant<X>) noexcept { return {}; }
template <auto X> constexpr integral_constant<-X> operator-(integral_constant<X>) noexcept { return {}; }

/* ---- extents, strides and offsets: each number in the type or in the object ---- */

enum __dynamic_extent_type : size_t { dynamic_extent = static_cast<size_t>(-1) };
enum __dynamic_stride_type : size_t { dynamic_stride = static_cast<size_t>(-1) };
enum __dynamic_offset_type : ptrdiff_t { dynamic_offset = std::numeric_limits<ptrdiff_t>::min() };
namespace detail {
template <class Index, class Each, Each Dynamic, Each... Values>
class Numbers {
 protected:
  static constexpr size_t kRank = sizeof...(Values), kOpen = (size_t(Values == Dynamic) + ... + 0);
  static constexpr Each fixed(size_t i) noexcept {
    const Each all[] = {Values..., Each()};
    return all[i];
  }
  Index open[kOpen ? kOpen : 1] = {};
  constexpr Numbers() = default;
  template <class... Given>
  constexpr explicit Numbers(std::in_place_t, Given... given) noexcept {
    const Index all[] = {Index(given)..., Index()};
    if constexpr (sizeof...(Given) == kOpen) {
      for (size_t i = 0; i < kOpen; ++i) open[i] = all[i];
    } else {
      for (size_t i = 0, n = 0; i < kRank; ++i)
        if (fixed(i) == Dynamic) open[n++] = all[i];
    }
  }
  constexpr Index number(size_t i) const noexcept {
    if (fixed(i) != Dynamic) return Index(fixed(i));
    size_t n = 0;
    for (size_t k = 0; k < i; ++k) n += fixed(k) == Dynamic;
    return open[n];
  }
};
template <class Index, size_t Rank, size_t Open, class... Given>
concept given = (std::is_convertible_v<Given, Index> && ...) && sizeof...(Given) != 0 && (sizeof...(Given) == Open || sizeof...(Given) == Rank);
template <class T, auto Dynamic> inline constexpr auto fixed_or = Dynamic;
template <integral auto V, auto Dynamic> inline constexpr auto fixed_or<integral_constant<V>, Dynamic> = decltype(Dynamic)(V);
template <size_t V> struct same_size;
}  // namespace detail
#define CUDA_EMU_TILE_NUMBERS(NAME, ONE, EACH, DYNAMIC, INDEX)                                                                                  \
  template <integral Index, EACH... Values>                                                                                                      \
  struct NAME : private detail::Numbers<Index, EACH, DYNAMIC, Values...> {                                                                       \
   private:                                                                                                                                      \
    using Base = detail::Numbers<Index, EACH, DYNAMIC, Values...>;                                                                               \
                                                                                                                                                 \
   public:                                                                                                                                       \
    using ONE##_type = Index;                                                                                                                    \
    using rank_type = size_t;                                                                                                                    \
    static constexpr rank_type rank() noexcept { return Base::kRank; }                                                                           \
    static constexpr rank_type rank_dynamic() noexcept { return Base::kOpen; }                                                                   \
    static constexpr EACH static_##INDEX(rank_type i) noexcept { return Base::fixed(i); }                                                        \
    constexpr Index INDEX(rank_type i) const noexcept { return Base::number(i); }                                                                \
    constexpr NAME() = default;                                                                                                                  \
    template <class... Given>                                                                                                                    \
      requires detail::given<Index, sizeof...(Values), Base::kOpen, Given...>                                                                    \
    constexpr explicit NAME(Given... given) noexcept : Base(std::in_place, given...) {}                                                          \
  };
CUDA_EMU_TILE_NUMBERS(extents, index, size_t, dynamic_extent, extent)
CUDA_EMU_TILE_NUMBERS(strides, stride, size_t, dynamic_stride, stride)
CUDA_EMU_TILE_NUMBERS(offsets, offset, ptrdiff_t, dynamic_offset, offset)
#undef CUDA_EMU_TILE_NUMBERS
template <class... T> extents(T...) -> extents<uint32_t, size_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_extent>)...>;
template <class... T> strides(T...) -> strides<uint32_t, size_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_stride>)...>;
template <class... T> offsets(T...) -> offsets<int32_t, ptrdiff_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_offset>)...>;
namespace detail {
template <class T> inline constexpr bool is_extents = false;
template <class I, size_t... E> inline constexpr bool is_extents<extents<I, E...>> = true;
template <class T> inline constexpr bool is_strides = false;
template <class I, size_t... E> inline constexpr bool is_strides<strides<I, E...>> = true;
template <class T> inline constexpr bool is_offsets = false;
template <class I, ptrdiff_t... E> inline constexpr bool is_offsets<offsets<I, E...>> = true;
}  // namespace detail
template <class T> concept extents_like = detail::is_extents<std::remove_cv_t<T>>;
template <class T> concept strides_like = detail::is_strides<std::remove_cv_t<T>>;
template <class T> concept offsets_like = detail::is_offsets<std::remove_cv_t<T>>;
template <class T> concept shape_like = extents_like<T> && std::remove_cv_t<T>::rank_dynamic() == 0;
#define CUDA_EMU_TILE_EQUAL(LIKE, NAME)                              \
  template <LIKE L, LIKE R>                                          \
  constexpr bool operator==(const L& l, const R& r) noexcept {       \
    if (L::rank() != R::rank()) return false;                        \
    for (size_t i = 0; i < L::rank(); ++i)                           \
      if (l.NAME(i) != r.NAME(i)) return false;                      \
    return true;                                                     \
  }
CUDA_EMU_TILE_EQUAL(extents_like, extent) CUDA_EMU_TILE_EQUAL(strides_like, stride) CUDA_EMU_TILE_EQUAL(offsets_like, offset)
#undef CUDA_EMU_TILE_EQUAL

template <size_t... N> using shape = extents<uint32_t, N...>;
namespace detail {
template <class S> consteval size_t size() {
  size_t n = 1;
  for (size_t i = 0; i < S::rank(); ++i) n *= S::static_extent(i);
  return n;
}
template <class S> consteval bool fits_a_tile() {
  if (!std::is_same_v<typename S::index_type, uint32_t>) return false;
  size_t n = 1;
  for (size_t i = 0; i < S::rank(); ++i) {
    const size_t e = S::static_extent(i);
    if (!e || e & (e - 1) || e > 16777216) return false;
    n *= e;
    if (n > 16777216) return false;
  }
  return true;
}
template <class T, class U> consteval bool same_shape() {
  if (T::rank() != U::rank()) return false;
  for (size_t i = 0; i < T::rank(); ++i)
    if (T::static_extent(i) != U::static_extent(i)) return false;
  return true;
}
// The extents of the smaller rank stand at the end.
template <class S> consteval size_t from_end(size_t i) { return i < S::rank() ? S::static_extent(S::rank() - 1 - i) : 1; }
template <class T, class U> consteval bool meets() {
  for (size_t i = 0; i < T::rank() && i < U::rank(); ++i)
    if (from_end<T>(i) != from_end<U>(i) && from_end<T>(i) != 1 && from_end<U>(i) != 1) return false;
  return true;
}
template <class T, class U> consteval bool grows_to() {
  if (T::rank() > U::rank()) return false;
  for (size_t i = 0; i < T::rank(); ++i)
    if (from_end<T>(i) != from_end<U>(i) && from_end<T>(i) != 1) return false;
  return true;
}
template <class T, class U, class I = std::make_index_sequence<(T::rank() > U::rank() ? T::rank() : U::rank())>> struct Common;
template <class T, class U, size_t... I>
struct Common<T, U, std::index_sequence<I...>> {
  static consteval size_t extent(size_t i) { return from_end<T>(i) == 1 ? from_end<U>(i) : from_end<T>(i); }
  using type = shape<extent(sizeof...(I) - 1 - I)...>;
};
}  // namespace detail
template <class T, class U> concept same_shape = shape_like<T> && shape_like<U> && detail::same_shape<std::remove_cv_t<T>, std::remove_cv_t<U>>();
template <shape_like T> inline constexpr size_t shape_size_v = detail::size<std::remove_cv_t<T>>();
template <class T> concept tile_shape = shape_like<T> && detail::fits_a_tile<std::remove_cv_t<T>>();
template <class T, class U> concept shape_broadcast_compatible = shape_like<T> && shape_like<U> && detail::meets<T, U>();
template <class T, class U> concept shape_broadcastable_to = shape_like<T> && shape_like<U> && detail::grows_to<T, U>();
template <shape_like T, shape_like U> requires shape_broadcast_compatible<T, U> using shape_broadcast_t = typename detail::Common<T, U>::type;

/* ---- what may be in a tile. FP8, FP4 and TF32 are not there yet ---- */

namespace detail {
template <class T> inline constexpr bool whole = std::is_integral_v<T> && sizeof(T) <= 8;
template <class T> struct Real { static constexpr bool there = false; static constexpr int wide = -1; };
template <> struct Real<float> : emu::rounding::F32 { static constexpr bool there = true; static constexpr int wide = 1; };
template <> struct Real<double> : emu::rounding::F64 { static constexpr bool there = true; static constexpr int wide = 2; };
template <> struct Real<__half> : emu::half_detail::Format<__half> { static constexpr bool there = true; static constexpr int wide = 0; };
template <> struct Real<__nv_bfloat16> : emu::half_detail::Format<__nv_bfloat16> { static constexpr bool there = true; static constexpr int wide = 0; };
template <class T> inline constexpr bool real = Real<T>::there;
template <class T> inline constexpr bool number = whole<T> || real<T>;
template <class T> inline constexpr bool pointer = false;
template <class T> inline constexpr bool pointer<T*> = number<std::remove_cv_t<T>> || std::is_void_v<T>;
template <class T> inline constexpr bool element = number<T> || pointer<T>;
}  // namespace detail
template <class E, class S> requires detail::element<E> && tile_shape<S> class tile;
namespace detail {
template <class T> struct Parts { using Element = T; using Shape = shape<>; static constexpr bool like = element<T>, scalar = element<T>; };
template <class E, class S> struct Parts<tile<E, S>> { using Element = E; using Shape = S; static constexpr bool like = true, scalar = false; };
template <class T> using Element = typename Parts<std::remove_cv_t<T>>::Element;
template <class T> using Shape = typename Parts<std::remove_cv_t<T>>::Shape;
}  // namespace detail
template <class T> concept tile_like = detail::Parts<std::remove_cv_t<T>>::like;
template <class T> concept pointer_tile = tile_like<T> && detail::pointer<detail::Element<T>>;
template <class T> concept numeric_tile = tile_like<T> && detail::number<detail::Element<T>>;
template <class T> concept arithmetic_tile = numeric_tile<T>;
template <class T> concept floating_point_tile = numeric_tile<T> && detail::real<detail::Element<T>>;
template <class T> concept basic_floating_point_tile = floating_point_tile<T>;
template <class T> concept integral_tile = numeric_tile<T> && detail::whole<detail::Element<T>>;
template <class T> concept scalar = tile_like<T> && detail::Parts<std::remove_cv_t<T>>::scalar;
template <class T> concept integral_scalar = integral_tile<T> && scalar<T>;
template <class T> concept floating_point_scalar = floating_point_tile<T> && scalar<T>;
template <class T> concept basic_floating_point_scalar = floating_point_scalar<T>;
template <class T> concept arithmetic_scalar = arithmetic_tile<T> && scalar<T>;
template <class T> concept numeric_scalar = numeric_tile<T> && scalar<T>;
template <class T> concept pointer_scalar = pointer_tile<T> && scalar<T>;
template <tile_like T> using tile_element_t = detail::Element<T>;
template <tile_like T> using tile_shape_t = detail::Shape<T>;
template <tile_like T> inline constexpr size_t tile_rank_v = tile_shape_t<T>::rank();
template <tile_like T> inline constexpr size_t tile_size_v = shape_size_v<tile_shape_t<T>>;
template <class T, class U> concept broadcastable_to = tile_like<T> && tile_shape<U> && shape_broadcastable_to<tile_shape_t<T>, std::remove_cv_t<U>>;
template <class T, class U>
concept broadcast_compatible = tile_like<T> && tile_like<U> && shape_broadcast_compatible<tile_shape_t<T>, tile_shape_t<U>> && tile_shape<shape_broadcast_t<tile_shape_t<T>, tile_shape_t<U>>>;

/* ---- which types turn into which, and the type of two together ---- */

namespace detail {
template <class T, class U>
struct Both {  // whole numbers as C++ has them, but nothing becomes an int first. A whole number becomes the floating point number beside it
  static consteval auto pick() {
    if constexpr (std::is_same_v<T, U>) return std::type_identity<T>{};
    else if constexpr (real<T> && real<U>) { if constexpr (Real<T>::wide >= Real<U>::wide) return std::type_identity<T>{}; else return std::type_identity<U>{}; }
    else if constexpr (real<T>) return std::type_identity<T>{};
    else if constexpr (real<U>) return std::type_identity<U>{};
    else if constexpr (sizeof(T) < 4 || sizeof(U) < 4) {
      if constexpr (std::is_same_v<T, bool>) return std::type_identity<U>{};
      else if constexpr (std::is_same_v<U, bool>) return std::type_identity<T>{};
      else if constexpr (sizeof(T) != sizeof(U)) {  // the wider one; if only that one has a sign, it holds the other
        return std::type_identity<std::conditional_t<(sizeof(T) > sizeof(U)), T, U>>{};
      } else if constexpr (std::is_signed_v<T> != std::is_signed_v<U>) return std::type_identity<std::conditional_t<std::is_signed_v<T>, U, T>>{};
      else return std::type_identity<std::conditional_t<std::is_same_v<T, char>, U, T>>{};
    } else return std::type_identity<decltype(T() + U())>{};
  }
  using type = typename decltype(pick())::type;
};
template <class From, class To> concept without_loss = requires(From v) { To{v}; };
template <class From, class To>
inline constexpr bool narrows = real<From> && whole<To> ? true
                              : real<From> && real<To> ? !std::is_same_v<From, To> && Real<From>::wide >= Real<To>::wide
                              : whole<From> && real<To> ? true
                              : pointer<From> ? std::is_same_v<To, bool>
                              : !without_loss<From, To>;
template <class From, class To> inline constexpr bool loses = narrows<From, To> && !(whole<From> && real<To>);
template <class From, class To>
inline constexpr bool turns_into = (number<From> && number<To>) || (pointer<From> && std::is_same_v<To, bool>) || (pointer<From> && pointer<To> && std::is_convertible_v<From, To>);
template <class T, class E> struct With { using type = tile<E, Shape<T>>; };
template <class T, class E> requires(Parts<T>::scalar) struct With<T, E> { using type = E; };
template <class T, class U, class E> struct Joint { using type = tile<E, shape_broadcast_t<Shape<T>, Shape<U>>>; };
template <class T, class U, class E> requires(Parts<T>::scalar && Parts<U>::scalar) struct Joint<T, U, E> { using type = E; };
// A number beside a tile takes the type of the tile.
template <class T, class U> struct Result { using type = typename Joint<T, U, typename Both<Element<T>, Element<U>>::type>::type; };
template <class T, class U> requires(!Parts<T>::scalar && Parts<U>::scalar) struct Result<T, U> { using type = typename Joint<T, U, Element<T>>::type; };
template <class T, class U> requires(Parts<T>::scalar && !Parts<U>::scalar) struct Result<T, U> { using type = typename Joint<T, U, Element<U>>::type; };
template <class T, class U> inline constexpr bool ordered = !(real<T> && real<U> && !std::is_same_v<T, U> && Real<T>::wide == Real<U>::wide);
template <class T, class U, class R> inline constexpr bool keeps = ordered<Element<T>, Element<U>> && !loses<Element<T>, Element<R>> && !loses<Element<U>, Element<R>>;
template <class T, class U> struct Compared { using type = typename Joint<T, U, typename Both<Element<T>, Element<U>>::type>::type; };
}  // namespace detail
template <class T, class U> concept scalar_convertible_to = scalar<T> && scalar<U> && detail::turns_into<std::remove_cv_t<T>, std::remove_cv_t<U>>;
template <class T, class U> concept non_narrowing_scalar_convertible_to = scalar_convertible_to<T, U> && !detail::narrows<std::remove_cv_t<T>, std::remove_cv_t<U>>;
template <class T, class U> concept pointer_comparable = pointer_scalar<T> && pointer_scalar<U> && requires { T{} == U{}; };
template <tile_like T, scalar E> using tile_with_element_t = typename detail::With<std::remove_cv_t<T>, std::remove_cv_t<E>>::type;
template <tile_like T, tile_like U, scalar E> requires broadcast_compatible<T, U> using mutual_broadcast_t = typename detail::Joint<std::remove_cv_t<T>, std::remove_cv_t<U>, std::remove_cv_t<E>>::type;
template <class T, class U>
concept arithmetic_tile_convertible = arithmetic_tile<T> && arithmetic_tile<U> && broadcast_compatible<T, U> && detail::keeps<T, U, typename detail::Result<std::remove_cv_t<T>, std::remove_cv_t<U>>::type>;
template <class T, class U>
concept arithmetic_tile_comparable = arithmetic_tile<T> && arithmetic_tile<U> && broadcast_compatible<T, U> && detail::keeps<T, U, typename detail::Compared<std::remove_cv_t<T>, std::remove_cv_t<U>>::type>;
template <arithmetic_tile T, arithmetic_tile U> requires arithmetic_tile_convertible<T, U> using arithmetic_tile_conversion_t = typename detail::Result<std::remove_cv_t<T>, std::remove_cv_t<U>>::type;
template <arithmetic_tile T, arithmetic_tile U> requires arithmetic_tile_comparable<T, U> using arithmetic_tile_comparison_t = typename detail::Compared<std::remove_cv_t<T>, std::remove_cv_t<U>>::type;
template <class T, class U> concept tile_convertible_to = tile_like<T> && tile_like<U> && scalar_convertible_to<tile_element_t<T>, tile_element_t<U>> && same_shape<tile_shape_t<T>, tile_shape_t<U>>;
template <class T, class U> concept non_narrowing_tile_convertible_to = tile_convertible_to<T, U> && non_narrowing_scalar_convertible_to<tile_element_t<T>, tile_element_t<U>>;
template <class T> concept bool_tile_convertible = tile_like<T> && scalar_convertible_to<tile_element_t<T>, bool>;
template <class T> concept loadable_tile = pointer_tile<T> && scalar<std::remove_pointer_t<tile_element_t<T>>> && !std::is_volatile_v<std::remove_pointer_t<tile_element_t<T>>>;
template <class T> concept storeable_tile = loadable_tile<T> && !std::is_const_v<std::remove_pointer_t<tile_element_t<T>>>;
template <loadable_tile T> using tile_load_t = tile_with_element_t<T, std::remove_cv_t<std::remove_pointer_t<tile_element_t<T>>>>;

/* ---- modes, each as a value and as a type ---- */

#define CUDA_EMU_TILE_MODE(NAME, LAST)                                       \
  template <NAME Value> requires(Value <= NAME::LAST)                        \
  struct NAME##_constant {                                                   \
    using type = NAME##_constant;                                            \
    using value_type = NAME;                                                 \
    static constexpr NAME value = Value;                                     \
    constexpr operator NAME() const noexcept { return Value; }               \
    constexpr NAME operator()() const noexcept { return Value; }             \
  };
enum class rounding_mode : unsigned char { round_ties_to_even, round_toward_zero, round_toward_negative, round_toward_positive, round_approximate, round_full, round_ties_to_away };
CUDA_EMU_TILE_MODE(rounding_mode, round_ties_to_away)
constexpr rounding_mode default_rounding_mode() noexcept { return rounding_mode::round_ties_to_even; }
using round_ties_to_even_t = rounding_mode_constant<rounding_mode::round_ties_to_even>;
using round_toward_zero_t = rounding_mode_constant<rounding_mode::round_toward_zero>;
using round_toward_negative_t = rounding_mode_constant<rounding_mode::round_toward_negative>;
using round_toward_positive_t = rounding_mode_constant<rounding_mode::round_toward_positive>;
using round_approximate_t = rounding_mode_constant<rounding_mode::round_approximate>;
using round_full_t = rounding_mode_constant<rounding_mode::round_full>;
using round_ties_to_away_t = rounding_mode_constant<rounding_mode::round_ties_to_away>;
using default_rounding_mode_t = rounding_mode_constant<default_rounding_mode()>;
enum class subnormals_rounding_mode : unsigned char { preserve_subnormals, round_subnormals_to_zero };
CUDA_EMU_TILE_MODE(subnormals_rounding_mode, round_subnormals_to_zero)
constexpr subnormals_rounding_mode default_subnormals_rounding_mode() noexcept { return subnormals_rounding_mode::preserve_subnormals; }
using preserve_subnormals_t = subnormals_rounding_mode_constant<subnormals_rounding_mode::preserve_subnormals>;
using round_subnormals_to_zero_t = subnormals_rounding_mode_constant<subnormals_rounding_mode::round_subnormals_to_zero>;
using default_subnormals_rounding_mode_t = subnormals_rounding_mode_constant<default_subnormals_rounding_mode()>;
enum class saturation_mode : unsigned char { saturate_none, saturate_finite };
CUDA_EMU_TILE_MODE(saturation_mode, saturate_finite)
using saturate_none_t = saturation_mode_constant<saturation_mode::saturate_none>;
using saturate_finite_t = saturation_mode_constant<saturation_mode::saturate_finite>;
enum class nan_propagation_mode : unsigned char { suppress_nan, propagate_nan };
CUDA_EMU_TILE_MODE(nan_propagation_mode, propagate_nan)
constexpr nan_propagation_mode default_nan_propagation_mode() noexcept { return nan_propagation_mode::suppress_nan; }
using suppress_nan_t = nan_propagation_mode_constant<nan_propagation_mode::suppress_nan>;
using propagate_nan_t = nan_propagation_mode_constant<nan_propagation_mode::propagate_nan>;
using default_nan_propagation_mode_t = nan_propagation_mode_constant<default_nan_propagation_mode()>;
enum class view_padding : unsigned char { zero, negative_zero, positive_inf, negative_inf, nan };
CUDA_EMU_TILE_MODE(view_padding, nan)
constexpr view_padding default_view_padding() noexcept { return view_padding::zero; }
using view_padding_zero_t = view_padding_constant<view_padding::zero>;
using view_padding_negative_zero_t = view_padding_constant<view_padding::negative_zero>;
using view_padding_positive_inf_t = view_padding_constant<view_padding::positive_inf>;
using view_padding_negative_inf_t = view_padding_constant<view_padding::negative_inf>;
using view_padding_nan_t = view_padding_constant<view_padding::nan>;
using default_view_padding_t = view_padding_constant<default_view_padding()>;
#undef CUDA_EMU_TILE_MODE
namespace detail {
template <rounding_mode M> inline constexpr bool exact = M <= rounding_mode::round_toward_positive;
template <rounding_mode M> inline constexpr emu::rounding::Mode toward = M == rounding_mode::round_toward_zero ? emu::rounding::rz : M == rounding_mode::round_toward_negative ? emu::rounding::rd
                                                                       : M == rounding_mode::round_toward_positive ? emu::rounding::ru : emu::rounding::rn;
template <rounding_mode M, class T> inline constexpr bool rounds = exact<M> && real<Element<T>>;
template <subnormals_rounding_mode S, class T> inline constexpr bool flushes = S == subnormals_rounding_mode::preserve_subnormals ? real<Element<T>> : std::is_same_v<Element<T>, float>;
}  // namespace detail

/* ---- the tile: elements row by row ---- */

namespace detail {
struct Access;
template <size_t Rank> struct Index { std::array<uint32_t, Rank> at; };
template <class S> constexpr Index<S::rank()> place(size_t flat) {
  Index<S::rank()> p{};
  for (size_t i = S::rank(); i-- > 0;) p.at[i] = uint32_t(flat % S::static_extent(i)), flat /= S::static_extent(i);
  return p;
}
// Where the element of a tile of shape From is that stands behind element `flat` of one of shape To.
template <class From, class To> constexpr size_t behind(size_t flat) {
  if constexpr (same_shape<From, To>()) return flat;
  else {
    const auto p = place<To>(flat);
    size_t at = 0;
    for (size_t i = 0; i < From::rank(); ++i) at = at * From::static_extent(i) + (From::static_extent(i) == 1 ? 0 : p.at[To::rank() - From::rank() + i]);
    return at;
  }
}
template <class To, class From, rounding_mode M = rounding_mode::round_ties_to_even> To converted(From);
// N elements: here, or on the heap where they would fill the small stack that the emulator gives a kernel.
template <class E, size_t N, bool Here = N * sizeof(E) <= 256> struct Room {
  static constexpr bool kHere = true;
  E e[N];
  constexpr E* at() noexcept { return e; }
  constexpr const E* at() const noexcept { return e; }
};
template <class E, size_t N> struct Room<E, N, false> {
  static constexpr bool kHere = false;
  std::unique_ptr<E[]> e{new E[N]};
  Room() = default;
  Room(const Room& o) { *this = o; }  // also for a move: the other tile keeps its numbers
  Room& operator=(const Room& o) {
    if (!e) e.reset(new E[N]);
    for (size_t i = 0; i < N; ++i) e[i] = o.e[i];
    return *this;
  }
  E* at() noexcept { return e.get(); }
  const E* at() const noexcept { return e.get(); }
};
}  // namespace detail

template <class E, class S>
  requires detail::element<E> && tile_shape<S>
class alignas(alignof(E)) tile final {
  using Room = detail::Room<E, shape_size_v<S>>;
  Room of;
  friend struct detail::Access;
  template <class T> constexpr void fill(const T& values, size_t& n) {
    if constexpr (std::is_array_v<T>) for (const auto& v : values) fill(v, n);
    else of.at()[n++] = static_cast<E>(values);
  }

 public:
  using element_type = E;
  using shape_type = S;
  using rank_type = typename S::rank_type;
  using index_type = typename S::index_type;
  tile() = default;
#define CUDA_EMU_TILE_VALUES(RANK, EXTENTS, DIMENSIONS, SAME)                                                                       \
  template <scalar T, EXTENTS>                                                                                                      \
    requires(S::rank() == RANK && (SAME)) && scalar_convertible_to<T, E> && (!detail::pointer<E>) && Room::kHere                    \
  consteval explicit(!non_narrowing_scalar_convertible_to<T, E>) tile(const T(&values) DIMENSIONS) noexcept : of{} {                \
    size_t n = 0;                                                                                                                   \
    fill(values, n);                                                                                                                \
  }                                                                                                                                 \
  template <scalar T, EXTENTS>                                                                                                      \
    requires(S::rank() == RANK && (SAME)) && scalar_convertible_to<T, E> && (!detail::pointer<E>) && (!Room::kHere)                 \
  explicit(!non_narrowing_scalar_convertible_to<T, E>) tile(const T(&values) DIMENSIONS) noexcept {                                 \
    size_t n = 0;                                                                                                                   \
    fill(values, n);                                                                                                                \
  }
#define CUDA_EMU_TILE_LIST(...) __VA_ARGS__
  CUDA_EMU_TILE_VALUES(1, CUDA_EMU_TILE_LIST(size_t A), [A], A == S::static_extent(0))
  CUDA_EMU_TILE_VALUES(2, CUDA_EMU_TILE_LIST(size_t A, size_t B), [A][B], A == S::static_extent(0) && B == S::static_extent(1))
  CUDA_EMU_TILE_VALUES(3, CUDA_EMU_TILE_LIST(size_t A, size_t B, size_t C), [A][B][C], A == S::static_extent(0) && B == S::static_extent(1) && C == S::static_extent(2))
  CUDA_EMU_TILE_VALUES(4, CUDA_EMU_TILE_LIST(size_t A, size_t B, size_t C, size_t D), [A][B][C][D],
                       A == S::static_extent(0) && B == S::static_extent(1) && C == S::static_extent(2) && D == S::static_extent(3))
  CUDA_EMU_TILE_VALUES(5, CUDA_EMU_TILE_LIST(size_t A, size_t B, size_t C, size_t D, size_t F), [A][B][C][D][F],
                       A == S::static_extent(0) && B == S::static_extent(1) && C == S::static_extent(2) && D == S::static_extent(3) && F == S::static_extent(4))
#undef CUDA_EMU_TILE_VALUES
#undef CUDA_EMU_TILE_LIST
  template <tile_like T>
    requires tile_convertible_to<T, tile>
  explicit(!non_narrowing_tile_convertible_to<T, tile>) tile(T x) noexcept;
  template <scalar T>
    requires(shape_size_v<S> == 1) && scalar_convertible_to<E, T>
  explicit operator T() noexcept { return detail::converted<T>(of.at()[0]); }
};
template <scalar E> tile(E) -> tile<std::remove_cv_t<E>, shape<>>;
template <class E, size_t A> tile(const E (&)[A]) -> tile<std::remove_cv_t<E>, shape<A>>;
template <class E, size_t A, size_t B> tile(const E (&)[A][B]) -> tile<std::remove_cv_t<E>, shape<A, B>>;
template <class E, size_t A, size_t B, size_t C> tile(const E (&)[A][B][C]) -> tile<std::remove_cv_t<E>, shape<A, B, C>>;
template <class E, size_t A, size_t B, size_t C, size_t D> tile(const E (&)[A][B][C][D]) -> tile<std::remove_cv_t<E>, shape<A, B, C, D>>;
template <class E, size_t A, size_t B, size_t C, size_t D, size_t F> tile(const E (&)[A][B][C][D][F]) -> tile<std::remove_cv_t<E>, shape<A, B, C, D, F>>;

/* ---- one element at a time ---- */

namespace detail {
template <class E> using Unsigned = std::make_unsigned_t<std::conditional_t<std::is_same_v<E, bool>, unsigned char, E>>;
struct Access {
  template <class T> static constexpr auto* all(T& x) {
    if constexpr (Parts<std::remove_cv_t<T>>::scalar) return &x;
    else return x.of.at();
  }
};
// A tile of type R from f(i) for each of its elements.
template <class R, class F> inline R made(F f) {
  R r;
  auto* const to = Access::all(r);
  for (size_t i = 0; i < size<Shape<R>>(); ++i) to[i] = f(i);
  return r;
}
template <class To, class T> inline auto element_at(const T& x, size_t flat) { return Access::all(x)[behind<Shape<T>, To>(flat)]; }

template <class E> inline bool is_nan(E v) {
  using F = Real<E>;
  const auto w = emu::bits<typename F::Bits>(v);
  return typename F::Bits(w & ((typename F::Bits(1) << (F::M + F::E)) - 1)) > typename F::Bits(typename F::Bits((1 << F::E) - 1) << F::M);
}
template <class E> inline E with_sign(E v, bool flip) {  // of −x and |x|
  using F = Real<E>;
  using B = typename F::Bits;
  if (is_nan(v)) return emu::rounding::add<F, emu::rounding::rn>(v, emu::rounding::special<F>(true, false));
  const B sign = B(B(1) << (F::M + F::E));
  return emu::bits<E>(B(flip ? emu::bits<B>(v) ^ sign : emu::bits<B>(v) & B(~sign)));
}
inline float flushed(float v) { return v == 0.0f || (emu::bits<uint32_t>(v) & 0x7F800000u) ? v : emu::bits<float>(emu::bits<uint32_t>(v) & 0x80000000u); }
template <subnormals_rounding_mode S, class E> inline E flush(E v) {
  if constexpr (S == subnormals_rounding_mode::round_subnormals_to_zero) return flushed(v);
  else return v;
}
// FP32 with a longer exponent, in the bits of an integer.
struct Long32 {
  typedef uint64_t Value, Bits;
  static constexpr int M = 23, E = 11;
  static constexpr Bits kNan = 0x7FFull << 23 | 1;
  static Value from(float v) {
    const emu::rounding::Number n = emu::rounding::number<Real<float>>(v);
    return n.kind == emu::rounding::Number::finite ? emu::rounding::rounded<Long32, emu::rounding::rn>(n.negative, n.m, n.e) : n.kind == emu::rounding::Number::nan ? kNan : emu::rounding::special<Long32>(n.negative, true);
  }
};
// f(format, numbers…), and 0 for what is below the normal numbers after it is rounded to 24 bits, as if the exponent went on.
template <subnormals_rounding_mode S, class F, class... E> inline auto rounded_by(F f, E... v) {
  using One = std::tuple_element_t<0, std::tuple<E...>>;
  const One r = f(std::type_identity<Real<One>>{}, v...);
  if constexpr (S == subnormals_rounding_mode::round_subnormals_to_zero) {
    const uint32_t w = emu::bits<uint32_t>(r);
    if ((w & 0x7FFFFFFFu) <= 0x00800000u && (f(std::type_identity<Long32>{}, Long32::from(v)...) >> 23 & 0x7FF) < 1023 - 126) return emu::bits<float>(w & 0x80000000u);
  }
  return r;
}
template <class To, class From, rounding_mode M> inline To converted(From v) {
  if constexpr (std::is_same_v<To, From>) return v;
  else if constexpr (pointer<From>) { if constexpr (std::is_same_v<To, bool>) return v != nullptr; else return To(v); }
  else if constexpr (std::is_same_v<To, bool>) {
    if constexpr (real<From>) return is_nan(v) || (emu::rounding::number<Real<From>>(v).kind != emu::rounding::Number::finite) || emu::rounding::number<Real<From>>(v).m != 0;
    else return v != From(0);
  } else if constexpr (whole<From> && whole<To>) return To(v);
  else if constexpr (whole<From>) {
    using Wide = unsigned long long;
    const bool negative = v < From(0);
    return emu::rounding::rounded<Real<To>, toward<M>>(false, 0, 0), v == From(0) ? emu::rounding::special<Real<To>>(false, false) : emu::rounding::rounded<Real<To>, toward<M>>(negative, negative ? Wide(0) - Wide(v) : Wide(v), 0);
  } else if constexpr (whole<To> && sizeof(To) == 1) {  // by way of 16 bits, whose upper part is lost
    return To(converted<std::conditional_t<std::is_signed_v<To>, int16_t, uint16_t>>(v));
  } else if constexpr (whole<To>) {  // toward zero, to the nearest number there is. A NaN gives 0, but the top bit alone where one of the two has 64 bits
    const emu::rounding::Number n = emu::rounding::number<Real<From>>(v);
    if (n.kind == emu::rounding::Number::nan) return sizeof(From) == 8 || sizeof(To) == 8 ? To(Unsigned<To>(1) << (8 * sizeof(To) - 1)) : To(0);
    const To most = std::numeric_limits<To>::max(), least = std::numeric_limits<To>::min();
    if (n.kind == emu::rounding::Number::infinite || (n.m && emu::rounding::width(n.m) + n.e > 64)) return n.negative ? least : most;
    const emu::rounding::Wide m = n.e >= 0 ? n.m << n.e : n.e < -127 ? 0 : n.m >> -n.e;
    if (n.negative) return m > emu::rounding::Wide(0) - emu::rounding::Wide(__int128(least)) ? least : To(-__int128(m));
    return m > emu::rounding::Wide(most) ? most : To(m);
  } else {
    const emu::rounding::Number n = emu::rounding::number<Real<From>>(v);
    if constexpr (Real<To>::wide == 0 && Real<From>::wide == 0) return converted<To, float, M>(converted<float>(v));
    else if constexpr (Real<To>::wide == 0 && M == rounding_mode::round_toward_zero) return is_nan(v) ? emu::bits<To>(Real<To>::kNan) : emu::half_detail::narrow<Real<To>, Real<From>, emu::rounding::rz>(v);
    else if constexpr (Real<To>::wide == 0) return emu::half_detail::narrow<Real<To>, Real<From>, toward<M>>(v);
    else if (n.kind == emu::rounding::Number::nan) {
      using F = Real<To>;
      using B = typename F::Bits;
      if constexpr (std::is_same_v<From, __nv_bfloat16> && sizeof(To) == 4) return emu::bits<To>(uint32_t(emu::bits<uint16_t>(v)) << 16);
      else if constexpr (sizeof(From) == 8) return emu::bits<To>(uint32_t(n.negative) << 31 | 0x7FC00000u | uint32_t(emu::bits<uint64_t>(v) >> 29 & 0x3FFFFFu));
      else if constexpr (sizeof(To) == 4) return emu::rounding::nan<F>();
      else return emu::bits<To>(B(B(n.negative) << 63 | B(0x7FF8) << 48 | B(emu::bits<typename Real<From>::Bits>(v) & ((1ull << Real<From>::M) - 1)) << (52 - Real<From>::M)));
    } else if (n.kind == emu::rounding::Number::infinite) return emu::rounding::special<Real<To>>(n.negative, true);
    else return emu::rounding::rounded<Real<To>, toward<M>>(n.negative, n.m, n.e);
  }
}

[[noreturn]] inline void by_zero() { emu::stop("a tile divided by a whole number 0: CUDA leaves it open"); }
struct Add {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::add<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else return E(Unsigned<E>(a) + Unsigned<E>(b));
  }
};
struct Sub {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::sub<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else return E(Unsigned<E>(a) - Unsigned<E>(b));
  }
};
struct Mul {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::mul<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else return E((unsigned long long)(a) * (unsigned long long)(b));
  }
};
struct Div {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::div<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else {
      if (b == E(0)) by_zero();
      if constexpr (std::is_signed_v<E>) { if (b == E(-1)) return E(Unsigned<E>(0) - Unsigned<E>(a)); }
      return E(a / b);
    }
  }
};
struct Rest {
  template <class E> static E of(E a, E b) {
    if (b == E(0)) by_zero();
    if constexpr (std::is_signed_v<E>) { if (b == E(-1)) return E(0); }
    return E(a % b);
  }
};
template <bool Up> struct Divided {
  template <class E> static E of(E a, E b) {
    const E q = Div::of(a, b), r = Rest::of(a, b);
    const bool positive = (r < E(0)) == (b < E(0));
    return r != E(0) && positive == Up ? E(Up ? q + 1 : q - 1) : q;
  }
};
struct High {  // of the numbers without their sign, for types with one too: so a GB10 has it
  template <class E> static E of(E a, E b) { return E((unsigned __int128)(Unsigned<E>(a)) * Unsigned<E>(b) >> 8 * sizeof(E)); }
};
template <bool Larger, bool Spread = false> struct Extreme {  // −0 is less than +0
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) {
      const bool x = is_nan(a), y = is_nan(b);
      if (x || y) {
        if constexpr (Spread) return sizeof(E) == 8 ? emu::bits<E>(typename Real<E>::Bits(0x7FF8000000000000ull)) : emu::bits<E>(Real<E>::kNan);
        return x && y ? with_sign(b, false) : x ? b : a;
      }
      using B = typename Real<E>::Bits;
      const auto order = [](E v) { const auto w = std::make_signed_t<B>(emu::bits<B>(v)); return w < 0 ? std::make_signed_t<B>(~w | std::make_signed_t<B>(B(1) << (8 * sizeof(B) - 1))) : w; };
      return (order(a) < order(b)) == Larger ? b : a;
    } else return (a < b) == Larger ? b : a;
  }
};
struct And { template <class E> static E of(E a, E b) { return E(a & b); } };
struct Or { template <class E> static E of(E a, E b) { return E(a | b); } };
struct Xor { template <class E> static E of(E a, E b) { return E(a ^ b); } };

template <class Op, class R, class L, class T> inline R both(const L& a, const T& b) {
  using E = Element<R>;
  return made<R>([&](size_t i) { return Op::of(converted<E>(element_at<Shape<R>>(a, i)), converted<E>(element_at<Shape<R>>(b, i))); });
}
template <class Op, rounding_mode M, subnormals_rounding_mode S, class R, class L, class T> inline R both_by(const L& a, const T& b) {
  using E = Element<R>;
  return made<R>([&](size_t i) { return rounded_by<S>([](auto format, auto x, auto y) { return Op::template in<typename decltype(format)::type, toward<M>>(x, y); }, flush<S>(converted<E>(element_at<Shape<R>>(a, i))), flush<S>(converted<E>(element_at<Shape<R>>(b, i)))); });
}
template <class C, class F, class L, class T> inline mutual_broadcast_t<L, T, bool> compared(const L& a, const T& b, F f) {
  using R = mutual_broadcast_t<L, T, bool>;
  using E = Element<C>;
  return made<R>([&](size_t i) { return f(converted<E>(element_at<Shape<R>>(a, i)), converted<E>(element_at<Shape<R>>(b, i))); });
}
// −1, 0 or 1, and 2 if one of the two is a NaN.
template <class E> inline int order(E a, E b) {
  if constexpr (real<E>) {
    if (is_nan(a) || is_nan(b)) return 2;
    if constexpr (sizeof(E) == 2) return order(converted<float>(a), converted<float>(b));
  }
  if constexpr (sizeof(E) != 2 || !real<E>) return a < b ? -1 : a > b;
}
}  // namespace detail

template <class E, class S>
  requires detail::element<E> && tile_shape<S>
template <tile_like T>
  requires tile_convertible_to<T, tile<E, S>>
inline tile<E, S>::tile(T x) noexcept {
  for (size_t i = 0; i < shape_size_v<S>; ++i) of.at()[i] = detail::converted<E>(detail::Access::all(x)[i]);
}

/* ---- operators ---- */

#define CUDA_EMU_TILE_BINARY(OP, NAME, HOW)                                                                                        \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R>                                       \
  inline arithmetic_tile_conversion_t<L, R> operator OP(L a, R b) noexcept { return detail::both<detail::HOW, arithmetic_tile_conversion_t<L, R>>(a, b); } \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R>                                       \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b) noexcept { return a OP b; }                                             \
  template <rounding_mode M = default_rounding_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile L, arithmetic_tile R> \
    requires arithmetic_tile_convertible<L, R> && detail::rounds<M, arithmetic_tile_conversion_t<L, R>> && detail::flushes<S, arithmetic_tile_conversion_t<L, R>> \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b, rounding_mode_constant<M>, subnormals_rounding_mode_constant<S> = {}) noexcept { \
    return detail::both_by<detail::HOW, M, S, arithmetic_tile_conversion_t<L, R>>(a, b);                                           \
  }
CUDA_EMU_TILE_BINARY(+, add, Add) CUDA_EMU_TILE_BINARY(-, sub, Sub) CUDA_EMU_TILE_BINARY(*, mul, Mul) CUDA_EMU_TILE_BINARY(/, div, Div)
#undef CUDA_EMU_TILE_BINARY
#define CUDA_EMU_TILE_WHOLE(NAME, HOW)                                                             \
  template <integral_tile L, integral_tile R> requires arithmetic_tile_convertible<L, R>           \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b) noexcept { return detail::both<detail::HOW, arithmetic_tile_conversion_t<L, R>>(a, b); }
CUDA_EMU_TILE_WHOLE(operator%, Rest) CUDA_EMU_TILE_WHOLE(remainder, Rest) CUDA_EMU_TILE_WHOLE(ceildiv, Divided<true>) CUDA_EMU_TILE_WHOLE(floordiv, Divided<false>)
CUDA_EMU_TILE_WHOLE(mulhi, High) CUDA_EMU_TILE_WHOLE(operator&, And) CUDA_EMU_TILE_WHOLE(operator|, Or) CUDA_EMU_TILE_WHOLE(operator^, Xor)
#undef CUDA_EMU_TILE_WHOLE
#define CUDA_EMU_TILE_COMPARE(OP, HOLDS)                                                                                  \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_comparable<L, R>                               \
  inline mutual_broadcast_t<L, R, bool> operator OP(L a, R b) noexcept {                                                  \
    return detail::compared<arithmetic_tile_comparison_t<L, R>>(a, b, [](auto x, auto y) { const int o = detail::order(x, y); return HOLDS; }); \
  }                                                                                                                       \
  template <pointer_tile L, pointer_tile R> requires broadcast_compatible<L, R> && pointer_comparable<tile_element_t<L>, tile_element_t<R>> \
  inline mutual_broadcast_t<L, R, bool> operator OP(L a, R b) noexcept {                                                  \
    using T = mutual_broadcast_t<L, R, bool>;                                                                             \
    return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) OP detail::element_at<detail::Shape<T>>(b, i); }); \
  }
CUDA_EMU_TILE_COMPARE(<, o == -1) CUDA_EMU_TILE_COMPARE(<=, o == -1 || o == 0) CUDA_EMU_TILE_COMPARE(>, o == 1) CUDA_EMU_TILE_COMPARE(>=, o == 1 || o == 0)
CUDA_EMU_TILE_COMPARE(==, o == 0) CUDA_EMU_TILE_COMPARE(!=, o != 0)
#undef CUDA_EMU_TILE_COMPARE
template <pointer_tile T> inline tile_with_element_t<T, bool> operator==(T x, std::nullptr_t) noexcept { return x == tile_element_t<T>{nullptr}; }
template <pointer_tile T> inline tile_with_element_t<T, bool> operator!=(T x, std::nullptr_t) noexcept { return x != tile_element_t<T>{nullptr}; }
// The count of a shift past the width gives 0, or the sign for a number that has one.
#define CUDA_EMU_TILE_SHIFT(OP, EXPRESSION)                                                                    \
  template <integral_tile L, integral_tile R> requires broadcast_compatible<L, R>                              \
  inline mutual_broadcast_t<L, R, tile_element_t<L>> operator OP(L a, R b) noexcept {                          \
    using T = mutual_broadcast_t<L, R, tile_element_t<L>>;                                                     \
    using E = tile_element_t<L>;                                                                               \
    return detail::made<T>([&](size_t i) {                                                                     \
      const E x = detail::element_at<detail::Shape<T>>(a, i);                                                  \
      const auto by = (unsigned long long)(detail::element_at<detail::Shape<T>>(b, i));                        \
      if (by >= 8 * sizeof(E)) emu::stop("a tile shifted by its width or more, or by less than 0: CUDA leaves it open"); \
      return E(EXPRESSION);                                                                                    \
    });                                                                                                        \
  }
CUDA_EMU_TILE_SHIFT(<<, detail::Unsigned<E>(x) << by) CUDA_EMU_TILE_SHIFT(>>, x >> by)
#undef CUDA_EMU_TILE_SHIFT
template <arithmetic_tile T> inline auto operator+(T x) noexcept {
  if constexpr (integral_tile<T>) {
    using R = tile_with_element_t<T, decltype(+tile_element_t<T>())>;
    return detail::made<R>([&](size_t i) { return tile_element_t<R>(detail::Access::all(x)[i]); });
  } else return x;
}
template <pointer_tile T> inline T operator+(T x) noexcept { return x; }
template <arithmetic_tile T> inline T operator-(T x) noexcept {
  using E = tile_element_t<T>;
  return detail::made<T>([&](size_t i) {
    const E v = detail::Access::all(x)[i];
    if constexpr (detail::real<E>) return detail::with_sign(v, true);
    else return E(detail::Unsigned<E>(0) - detail::Unsigned<E>(v));
  });
}
template <integral_tile T> inline T operator~(T x) noexcept { return detail::made<T>([&](size_t i) { return tile_element_t<T>(~detail::Access::all(x)[i]); }); }
template <bool_tile_convertible L, bool_tile_convertible R> requires broadcast_compatible<L, R>
inline mutual_broadcast_t<L, R, bool> operator&&(L a, R b) noexcept { return detail::both<detail::And, mutual_broadcast_t<L, R, bool>>(a, b); }
template <bool_tile_convertible L, bool_tile_convertible R> requires broadcast_compatible<L, R>
inline mutual_broadcast_t<L, R, bool> operator||(L a, R b) noexcept { return detail::both<detail::Or, mutual_broadcast_t<L, R, bool>>(a, b); }
template <bool_tile_convertible T> inline tile_with_element_t<T, bool> operator!(T x) noexcept {
  return detail::made<tile_with_element_t<T, bool>>([&](size_t i) { return !detail::converted<bool>(detail::Access::all(x)[i]); });
}
// Pointers count elements.
template <pointer_tile L, integral_tile R> requires broadcast_compatible<L, R> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<L>>>)
inline mutual_broadcast_t<L, R, tile_element_t<L>> operator+(L a, R b) noexcept {
  using T = mutual_broadcast_t<L, R, tile_element_t<L>>;
  return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) + ptrdiff_t(detail::element_at<detail::Shape<T>>(b, i)); });
}
template <integral_tile L, pointer_tile R> requires broadcast_compatible<L, R> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<R>>>)
inline mutual_broadcast_t<L, R, tile_element_t<R>> operator+(L a, R b) noexcept { return b + a; }
template <pointer_tile L, integral_tile R> requires broadcast_compatible<L, R> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<L>>>)
inline mutual_broadcast_t<L, R, tile_element_t<L>> operator-(L a, R b) noexcept {
  using T = mutual_broadcast_t<L, R, tile_element_t<L>>;
  return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) - ptrdiff_t(detail::element_at<detail::Shape<T>>(b, i)); });
}
template <pointer_tile L, pointer_tile R> requires broadcast_compatible<L, R> && pointer_comparable<tile_element_t<L>, tile_element_t<R>> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<L>>>)
inline mutual_broadcast_t<L, R, ptrdiff_t> operator-(L a, R b) noexcept {
  using T = mutual_broadcast_t<L, R, ptrdiff_t>;
  return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) - detail::element_at<detail::Shape<T>>(b, i); });
}

/* ---- functions of elements ---- */

#define CUDA_EMU_TILE_EXTREME(NAME, LARGER)                                                                                                                                                            \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R>                                                                                                           \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b) noexcept { return detail::both<detail::Extreme<LARGER>, arithmetic_tile_conversion_t<L, R>>(a, b); }                                         \
  template <nan_propagation_mode N = default_nan_propagation_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile L, arithmetic_tile R>                             \
    requires arithmetic_tile_convertible<L, R> && basic_floating_point_tile<arithmetic_tile_conversion_t<L, R>> && detail::flushes<S, arithmetic_tile_conversion_t<L, R>>                               \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b, nan_propagation_mode_constant<N>, subnormals_rounding_mode_constant<S> = {}) noexcept {                                                     \
    using T = arithmetic_tile_conversion_t<L, R>;                                                                                                                                                      \
    using E = tile_element_t<T>;                                                                                                                                                                       \
    return detail::made<T>([&](size_t i) {                                                                                                                                                             \
      return detail::Extreme<LARGER, N == nan_propagation_mode::propagate_nan>::of(detail::flush<S>(detail::converted<E>(detail::element_at<detail::Shape<T>>(a, i))),                                  \
                                                                                   detail::flush<S>(detail::converted<E>(detail::element_at<detail::Shape<T>>(b, i))));                                 \
    });                                                                                                                                                                                                \
  }
CUDA_EMU_TILE_EXTREME(max, true) CUDA_EMU_TILE_EXTREME(min, false)
#undef CUDA_EMU_TILE_EXTREME
template <rounding_mode M = default_rounding_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile L, arithmetic_tile R, basic_floating_point_tile A>
  requires broadcastable_to<L, tile_shape_t<A>> && broadcastable_to<R, tile_shape_t<A>> && non_narrowing_scalar_convertible_to<tile_element_t<L>, tile_element_t<A>> &&
           non_narrowing_scalar_convertible_to<tile_element_t<R>, tile_element_t<A>> && detail::rounds<M, A> && detail::flushes<S, A>
inline A fma(L a, R b, A c, rounding_mode_constant<M> = {}, subnormals_rounding_mode_constant<S> = {}) noexcept {
  using E = tile_element_t<A>;
  return detail::made<A>([&](size_t i) {
    const auto of = [&](const auto& x) { return detail::flush<S>(detail::converted<E>(detail::element_at<detail::Shape<A>>(x, i))); };
    return detail::rounded_by<S>([](auto format, auto x, auto y, auto z) { return emu::rounding::fma<typename decltype(format)::type, detail::toward<M>>(x, y, z); }, of(a), of(b), of(c));
  });
}
template <arithmetic_tile T> inline T abs(T x) noexcept {
  using E = tile_element_t<T>;
  return detail::made<T>([&](size_t i) {
    const E v = detail::Access::all(x)[i];
    if constexpr (detail::real<E>) return detail::with_sign(v, false);
    else return v < E(0) ? E(detail::Unsigned<E>(0) - detail::Unsigned<E>(v)) : v;
  });
}
template <floating_point_tile T> inline tile_with_element_t<T, bool> isnan(T x) noexcept { return detail::made<tile_with_element_t<T, bool>>([&](size_t i) { return detail::is_nan(detail::Access::all(x)[i]); }); }
template <floating_point_tile T> inline tile_with_element_t<T, bool> isinf(T x) noexcept {
  return detail::made<tile_with_element_t<T, bool>>([&](size_t i) { return emu::rounding::number<detail::Real<tile_element_t<T>>>(detail::Access::all(x)[i]).kind == emu::rounding::Number::infinite; });
}
template <tile_like T, bool_tile_convertible C> requires broadcastable_to<C, tile_shape_t<T>>
inline T select(C condition, T a, T b) noexcept {
  return detail::made<T>([&](size_t i) { return detail::converted<bool>(detail::element_at<detail::Shape<T>>(condition, i)) ? detail::Access::all(a)[i] : detail::Access::all(b)[i]; });
}
template <tile_like T> inline T full(tile_element_t<T> v) noexcept { return detail::made<T>([&](size_t) { return v; }); }
template <numeric_tile T> inline T zeros() noexcept { return full<T>(detail::converted<tile_element_t<T>>(0)); }
template <numeric_tile T> inline T ones() noexcept { return full<T>(detail::converted<tile_element_t<T>>(1)); }
template <integral_tile T> requires((tile_size_v<T> - 1) <= std::numeric_limits<tile_element_t<T>>::max())
inline T iota() noexcept { return detail::made<T>([](size_t i) { return tile_element_t<T>(i); }); }
template <scalar E, tile_like T> requires tile_convertible_to<T, tile_with_element_t<T, E>>
inline tile_with_element_t<T, E> element_cast(T x) noexcept {
  return detail::made<tile_with_element_t<T, E>>([&](size_t i) { return detail::converted<std::remove_cv_t<E>>(detail::Access::all(x)[i]); });
}
template <scalar E, floating_point_tile T, class..., rounding_mode M>
  requires floating_point_scalar<E> && (detail::exact<M>) && (M <= rounding_mode::round_toward_zero || !detail::narrows<tile_element_t<T>, std::remove_cv_t<E>> || sizeof(E) == 4)
inline tile_with_element_t<T, E> element_cast(T x, rounding_mode_constant<M>) noexcept {
  return detail::made<tile_with_element_t<T, E>>([&](size_t i) { return detail::converted<std::remove_cv_t<E>, tile_element_t<T>, M>(detail::Access::all(x)[i]); });
}
template <scalar E, tile_like T> requires(sizeof(E) == sizeof(tile_element_t<T>))
inline tile_with_element_t<T, E> element_bitcast(T x) noexcept {
  return detail::made<tile_with_element_t<T, E>>([&](size_t i) {
    std::remove_cv_t<E> v;
    memcpy(&v, &detail::Access::all(x)[i], sizeof v);
    return v;
  });
}

/* ---- shapes ---- */

template <tile_shape S, tile_like T> requires(tile_size_v<T> == shape_size_v<S>)
inline tile<tile_element_t<T>, std::remove_cv_t<S>> reshape(T x, S = {}) noexcept {
  return detail::made<tile<tile_element_t<T>, std::remove_cv_t<S>>>([&](size_t i) { return detail::Access::all(x)[i]; });
}
template <tile_shape S, tile_like T> requires broadcastable_to<T, S>
inline tile<tile_element_t<T>, S> broadcast(T x, S = {}) noexcept { return detail::made<tile<tile_element_t<T>, S>>([&](size_t i) { return detail::element_at<S>(x, i); }); }
namespace detail {
template <class T> struct Flipped { using type = T; };
template <class E, size_t A, size_t B, size_t... More> struct Flipped<tile<E, shape<A, B, More...>>> { using type = tile<E, shape<B, A, More...>>; };
template <class S> constexpr size_t flat(const Index<S::rank()>& p) {
  size_t at = 0;
  for (size_t i = 0; i < S::rank(); ++i) at = at * S::static_extent(i) + p.at[i];
  return at;
}
template <class S, size_t D, size_t N, class I = std::make_index_sequence<S::rank()>> struct Replaced;
template <class S, size_t D, size_t N, size_t... I> struct Replaced<S, D, N, std::index_sequence<I...>> { using type = shape<(I == D ? N : S::static_extent(I))...>; };
}  // namespace detail
template <tile_like T> using tile_transpose_t = typename detail::Flipped<std::remove_cv_t<T>>::type;
template <tile_like T> inline tile_transpose_t<T> transpose(T x) noexcept {  // the first two dimensions
  if constexpr (tile_rank_v<T> < 2) return x;
  else return detail::made<tile_transpose_t<T>>([&](size_t i) {
    auto p = detail::place<tile_shape_t<tile_transpose_t<T>>>(i);
    std::swap(p.at[0], p.at[1]);
    return detail::Access::all(x)[detail::flat<tile_shape_t<T>>(p)];
  });
}
template <class T, class U, size_t D>
concept concatenation_compatible = tile_like<T> && std::is_same_v<std::remove_cv_t<T>, std::remove_cv_t<U>> && (D < tile_rank_v<T>) && tile_shape<typename detail::Replaced<tile_shape_t<T>, D, 2 * tile_shape_t<T>::static_extent(D)>::type>;
template <tile_like T, tile_like U, size_t D> requires concatenation_compatible<T, U, D>
using concatenation_t = tile<tile_element_t<T>, typename detail::Replaced<tile_shape_t<T>, D, 2 * tile_shape_t<T>::static_extent(D)>::type>;
template <integral auto D, tile_like T, tile_like U> requires(D >= 0) && concatenation_compatible<T, U, size_t(D)>
inline concatenation_t<T, U, size_t(D)> cat(T a, U b, integral_constant<D> = {}) noexcept {
  using S = tile_shape_t<T>;
  return detail::made<concatenation_t<T, U, size_t(D)>>([&](size_t i) {
    auto p = detail::place<tile_shape_t<concatenation_t<T, U, size_t(D)>>>(i);
    const bool second = p.at[D] >= S::static_extent(D);
    if (second) p.at[D] -= uint32_t(S::static_extent(D));
    return detail::Access::all(second ? b : a)[detail::flat<S>(p)];
  });
}
namespace detail {
template <class S, class T> consteval bool divides() {
  if (S::rank() != T::rank()) return false;
  for (size_t i = 0; i < S::rank(); ++i)
    if (T::static_extent(i) % S::static_extent(i)) return false;
  return true;
}
// Element i of part `at` of a tile. Parts lie side by side, and `at` counts them.
template <class S, class T, class... I> inline size_t inside(size_t i, I... at) {
  const size_t part[] = {size_t(at)..., 0};
  auto p = place<S>(i);
  for (size_t d = 0; d < S::rank(); ++d) {
    if (part[d] >= T::static_extent(d) / S::static_extent(d)) emu::stop("extract or insert of a part that the tile does not have");
    p.at[d] += uint32_t(part[d] * S::static_extent(d));
  }
  return flat<T>(p);
}
}  // namespace detail
template <class S, class T> concept extractable_from = tile_shape<S> && tile_like<T> && detail::divides<std::remove_cv_t<S>, tile_shape_t<T>>();
template <tile_shape S, tile_like T, class... I> requires extractable_from<S, T> && (sizeof...(I) == S::rank()) && (std::is_convertible_v<I, size_t> && ...)
inline tile<tile_element_t<T>, S> extract(T x, S, I... at) noexcept {
  return detail::made<tile<tile_element_t<T>, S>>([&](size_t i) { return detail::Access::all(x)[detail::inside<S, tile_shape_t<T>>(i, size_t(at)...)]; });
}
template <tile_like Part, tile_like T, class... I>
  requires extractable_from<tile_shape_t<Part>, T> && (sizeof...(I) == tile_rank_v<Part>) && (std::is_convertible_v<I, size_t> && ...) && non_narrowing_scalar_convertible_to<tile_element_t<Part>, tile_element_t<T>>
[[nodiscard]] inline T insert(T x, Part part, I... at) noexcept {
  for (size_t i = 0; i < tile_size_v<Part>; ++i) detail::Access::all(x)[detail::inside<tile_shape_t<Part>, tile_shape_t<T>>(i, size_t(at)...)] = detail::converted<tile_element_t<T>>(detail::Access::all(part)[i]);
  return x;
}

/* ---- reductions along a dimension, which then has an extent of 1. Sums and products of floating point numbers are not there: their order is up to tileiras ---- */

template <tile_like T, size_t D> requires(D < tile_rank_v<T>) using reduction_result_t = tile<tile_element_t<T>, typename detail::Replaced<tile_shape_t<T>, D, 1>::type>;
namespace detail {
template <size_t D, class T, class Op> inline reduction_result_t<T, D> reduced(const T& x, Op op) {
  using R = reduction_result_t<T, D>;
  return made<R>([&](size_t i) {
    auto p = place<Shape<R>>(i);
    auto v = Access::all(x)[flat<Shape<T>>(p)];
    for (uint32_t k = 1; k < Shape<T>::static_extent(D); ++k) p.at[D] = k, v = op(v, Access::all(x)[flat<Shape<T>>(p)]);
    return v;
  });
}
}  // namespace detail
#define CUDA_EMU_TILE_REDUCE(NAME, KIND, HOW)                                                     \
  template <integral auto D, KIND T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)             \
  inline reduction_result_t<T, size_t(D)> NAME(T x, integral_constant<D> = {}) noexcept { return detail::reduced<size_t(D)>(x, [](auto a, auto b) { return detail::HOW::of(a, b); }); }
CUDA_EMU_TILE_REDUCE(reduce_max, integral_tile, Extreme<true>) CUDA_EMU_TILE_REDUCE(reduce_min, integral_tile, Extreme<false>)
CUDA_EMU_TILE_REDUCE(reduce_bitand, integral_tile, And) CUDA_EMU_TILE_REDUCE(reduce_bitor, integral_tile, Or) CUDA_EMU_TILE_REDUCE(reduce_bitxor, integral_tile, Xor)
CUDA_EMU_TILE_REDUCE(sum, integral_tile, Add) CUDA_EMU_TILE_REDUCE(prod, integral_tile, Mul)
#undef CUDA_EMU_TILE_REDUCE
template <integral auto D, bool_tile_convertible T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)
inline reduction_result_t<tile_with_element_t<T, bool>, size_t(D)> all_of(T x, integral_constant<D> = {}) noexcept { return detail::reduced<size_t(D)>(element_cast<bool>(x), [](bool a, bool b) { return a && b; }); }
template <integral auto D, bool_tile_convertible T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)
inline reduction_result_t<tile_with_element_t<T, bool>, size_t(D)> any_of(T x, integral_constant<D> = {}) noexcept { return detail::reduced<size_t(D)>(element_cast<bool>(x), [](bool a, bool b) { return a || b; }); }

/* ---- the block, and memory ---- */

inline uint3 bid() noexcept { return emu::running_lane(), emu::B.idx; }
inline dim3 num_blocks() noexcept { return emu::running_lane(), emu::B.grid; }

namespace detail {
template <class E> inline void reachable(const E* p) {
  if (!p) emu::stop("a tile in memory at a null address");
  if (uintptr_t(p) % alignof(E)) emu::stop("a tile in memory that is not aligned to its elements");
}
}  // namespace detail
template <loadable_tile T> inline tile_load_t<T> load(T from) noexcept {
  return detail::made<tile_load_t<T>>([&](size_t i) { return detail::reachable(detail::Access::all(from)[i]), *detail::Access::all(from)[i]; });
}
template <loadable_tile T, bool_tile_convertible M, tile_like P>
  requires broadcastable_to<M, tile_shape_t<T>> && broadcastable_to<P, tile_shape_t<T>> && non_narrowing_scalar_convertible_to<tile_element_t<P>, tile_element_t<tile_load_t<T>>>
inline tile_load_t<T> load_masked(T from, M mask, P padding) noexcept {
  using S = detail::Shape<T>;
  return detail::made<tile_load_t<T>>([&](size_t i) {
    if (!detail::converted<bool>(detail::element_at<S>(mask, i))) return detail::converted<tile_element_t<tile_load_t<T>>>(detail::element_at<S>(padding, i));
    return detail::reachable(detail::Access::all(from)[i]), *detail::Access::all(from)[i];
  });
}
template <storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V> inline void store(T to, V values) noexcept {
  for (size_t i = 0; i < tile_size_v<T>; ++i) detail::reachable(detail::Access::all(to)[i]), *detail::Access::all(to)[i] = detail::converted<tile_element_t<tile_load_t<T>>>(detail::Access::all(values)[i]);
}
template <storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V, bool_tile_convertible M> requires broadcastable_to<M, tile_shape_t<T>>
inline void store_masked(T to, V values, M mask) noexcept {
  for (size_t i = 0; i < tile_size_v<T>; ++i)
    if (detail::converted<bool>(detail::element_at<detail::Shape<T>>(mask, i))) detail::reachable(detail::Access::all(to)[i]), *detail::Access::all(to)[i] = detail::converted<tile_element_t<tile_load_t<T>>>(detail::Access::all(values)[i]);
}

/* ---- where the elements of a tensor are: strides count elements ---- */

namespace detail {
template <class E, class Layout, bool Right>
struct Mapping : private E {
  using extents_type = E;
  using rank_type = typename E::rank_type;
  using index_type = typename E::index_type;
  using layout_type = Layout;
  constexpr explicit Mapping(const E& e) noexcept : E(e) {}
  static constexpr bool is_always_strided() noexcept { return true; }
  static constexpr size_t static_stride(rank_type d) noexcept {
    size_t n = 1;
    for (size_t i = Right ? d + 1 : 0; i < (Right ? E::rank() : d); ++i) {
      if (E::static_extent(i) == dynamic_extent) return dynamic_stride;
      n *= E::static_extent(i);
    }
    return n;
  }
  constexpr index_type stride(rank_type d) const noexcept {
    index_type n = 1;
    for (size_t i = Right ? d + 1 : 0; i < (Right ? E::rank() : d); ++i) n *= extents().extent(i);
    return n;
  }
  constexpr const E& extents() const noexcept { return *this; }
};
}  // namespace detail
struct layout_right { template <extents_like E> using mapping = detail::Mapping<std::remove_cv_t<E>, layout_right, true>; };
struct layout_left { template <extents_like E> using mapping = detail::Mapping<std::remove_cv_t<E>, layout_left, false>; };
template <class St> requires(extents_like<St> || strides_like<St>) struct layout_strided;
template <extents_like E, class St> requires(extents_like<St> || strides_like<St>) && (E::rank() == St::rank())
class layout_strided_mapping {
  E e;
  St s;

 public:
  using extents_type = E;
  using rank_type = typename E::rank_type;
  using index_type = typename E::index_type;
  using layout_type = layout_strided<St>;
  constexpr layout_strided_mapping(const E& extents, const St& strides) noexcept : e(extents), s(strides) {}
  static constexpr bool is_always_strided() noexcept { return true; }
  static constexpr size_t static_stride(rank_type d) noexcept { if constexpr (strides_like<St>) return St::static_stride(d); else return St::static_extent(d); }
  constexpr index_type stride(rank_type d) const noexcept { if constexpr (strides_like<St>) return s.stride(d); else return s.extent(d); }
  constexpr const E& extents() const noexcept { return e; }
};
template <class St> requires(extents_like<St> || strides_like<St>) struct layout_strided { template <extents_like E> using mapping = layout_strided_mapping<std::remove_cv_t<E>, St>; };
template <class E>
struct default_accessor {
  using element_type = E;
  using reference = E&;
  using data_handle_type = E*;
  using offset_policy = default_accessor;
};

template <scalar E, extents_like Ex, class Layout = layout_right, class Accessor = default_accessor<E>>
class tensor_span : private Layout::template mapping<Ex>, private Accessor {
 public:
  using element_type = E;
  using value_type = std::remove_cv_t<E>;
  using layout_type = Layout;
  using mapping_type = typename Layout::template mapping<Ex>;
  using extents_type = typename mapping_type::extents_type;
  using index_type = typename extents_type::index_type;
  using rank_type = typename extents_type::rank_type;
  using accessor_type = Accessor;
  using data_handle_type = typename Accessor::data_handle_type;
  using reference = typename Accessor::reference;
  constexpr tensor_span(data_handle_type p, const mapping_type& m, const accessor_type& a = {}) noexcept : mapping_type(m), Accessor(a), handle(p) {}
  constexpr tensor_span(data_handle_type p, const extents_type& e, const layout_type& = {}, const accessor_type& a = {}) noexcept
    requires std::is_constructible_v<mapping_type, const extents_type&>
      : mapping_type(e), Accessor(a), handle(p) {}
  constexpr const extents_type& extents() const noexcept { return mapping_type::extents(); }
  constexpr index_type extent(rank_type i) const noexcept { return extents().extent(i); }
  static constexpr size_t static_extent(rank_type i) noexcept { return extents_type::static_extent(i); }
  static constexpr rank_type rank() noexcept { return extents_type::rank(); }
  static constexpr rank_type rank_dynamic() noexcept { return extents_type::rank_dynamic(); }
  constexpr const mapping_type& mapping() const noexcept { return *this; }
  constexpr const accessor_type& accessor() const noexcept { return *this; }
  constexpr auto data_handle() const noexcept { return handle; }

 private:
  data_handle_type handle;
};
template <class T, class M, class A = default_accessor<T>> requires(!extents_like<M>)
tensor_span(T*, const M&, const A& = {}) -> tensor_span<T, typename M::extents_type, typename M::layout_type, A>;
template <class T, extents_like E, class L = layout_right, class A = default_accessor<T>> tensor_span(T*, const E&, const L& = {}, const A& = {}) -> tensor_span<T, E, L, A>;
namespace detail {
template <class T> inline constexpr bool is_span = false;
template <class E, class X, class L, class A> inline constexpr bool is_span<tensor_span<E, X, L, A>> = true;
template <view_padding P, class E> inline E padding() {
  if constexpr (real<E>) {
    using F = Real<E>;
    if constexpr (P == view_padding::nan) return emu::bits<E>(typename F::Bits(emu::bits<typename F::Bits>(emu::rounding::special<F>(false, true)) | typename F::Bits(1) << (F::M - 1)));
    else return emu::rounding::special<F>(P == view_padding::negative_zero || P == view_padding::negative_inf, P == view_padding::positive_inf || P == view_padding::negative_inf);
  } else return E();
}
template <view_padding P, class T> inline constexpr bool pads = P == view_padding::zero || real<Element<T>>;
}  // namespace detail
template <class T> concept tensor_span_like = detail::is_span<std::remove_cv_t<T>>;

// A tensor cut into tiles. An index counts tiles. What is outside of the tensor stops, but not for a load or a store with _masked.
template <tensor_span_like Span, tile_shape TileShape> requires(Span::rank() == TileShape::rank())
class partition_view {
 public:
  using span_type = Span;
  using index_type = typename Span::index_type;
  using rank_type = typename Span::rank_type;
  using element_type = typename Span::element_type;
  using value_type = typename Span::value_type;
  using view_shape_type = TileShape;
  using view_tile_type = tile<value_type, TileShape>;
  constexpr partition_view(Span s, TileShape) noexcept : of(s) {}
  constexpr const Span& span() const noexcept { return of; }

  template <class... I> requires(sizeof...(I) == TileShape::rank()) && (scalar_convertible_to<I, index_type> && ...)
  view_tile_type load(I... at) const noexcept { return read<false, view_padding::zero>(at...); }
  template <view_padding P = default_view_padding(), class... I> requires(sizeof...(I) == TileShape::rank()) && (scalar_convertible_to<I, index_type> && ...) && detail::pads<P, view_tile_type>
  view_tile_type load_masked(I... at) const noexcept { return read<true, P>(at...); }
  template <view_padding P = default_view_padding(), class... I> requires(sizeof...(I) == TileShape::rank()) && (scalar_convertible_to<I, index_type> && ...) && detail::pads<P, view_tile_type>
  view_tile_type load_masked(view_padding_constant<P>, I... at) const noexcept { return read<true, P>(at...); }
  template <tile_like V, class... I>
    requires(sizeof...(I) == TileShape::rank()) && (scalar_convertible_to<I, index_type> && ...) && non_narrowing_tile_convertible_to<V, view_tile_type> && (!std::is_const_v<element_type>)
  void store(V x, I... at) const noexcept { write<false>(x, at...); }
  template <tile_like V, class... I>
    requires(sizeof...(I) == TileShape::rank()) && (scalar_convertible_to<I, index_type> && ...) && non_narrowing_tile_convertible_to<V, view_tile_type> && (!std::is_const_v<element_type>)
  void store_masked(V x, I... at) const noexcept { write<true>(x, at...); }

 private:
  Span of;
  template <class... I> element_type* address(bool& there, size_t i, I... tile_at) const {
    there = false;
    const __int128 at[] = {__int128(tile_at)..., 0};
    const auto p = detail::place<TileShape>(i);
    __int128 offset = 0;
    for (size_t d = 0; d < TileShape::rank(); ++d) {
      const __int128 x = at[d] * __int128(TileShape::static_extent(d)) + p.at[d];
      if (x < 0 || x >= __int128(of.extent(d))) return nullptr;
      offset += x * __int128(of.mapping().stride(d));
    }
    return there = true, of.data_handle() + ptrdiff_t(offset);
  }
  template <bool Masked, view_padding P, class... I> view_tile_type read(I... at) const {
    emu::running_lane();
    return detail::made<view_tile_type>([&](size_t i) -> value_type {
      bool there;
      const element_type* const p = address(there, i, at...);
      if (!there && !Masked) emu::stop("a tile that is not wholly in its tensor: use load_masked");
      if (!there) return detail::padding<P, value_type>();
      return detail::reachable(p), *p;
    });
  }
  template <bool Masked, class V, class... I> void write(const V& x, I... at) const {
    emu::running_lane();
    for (size_t i = 0; i < tile_size_v<view_tile_type>; ++i) {
      bool there;
      element_type* const p = address(there, i, at...);
      if (!there && !Masked) emu::stop("a tile that is not wholly in its tensor: use store_masked");
      if (there) detail::reachable(p), *p = detail::converted<value_type>(detail::Access::all(x)[i]);
    }
  }
};
}  // namespace cuda::tiles

namespace emu {
/* Runs a tile kernel, kernel<<<grid>>>(…): `body` once for each block. A launch here has whole warps, so one lane does the work of the block. */
template <class Body>
inline void run_tiles(dim3 grid, Body body) {
  run_grid(grid, 32, 0, [&] { if (B.cur->tid.x == 0) body(); });
}
}  // namespace emu
#endif
