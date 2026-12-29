// SPDX-License-Identifier: Apache-2.0
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp4.h>
#include <type_traits>

using F = __nv_fp4x4_e2m1;
static_assert(sizeof(F) == 2 && alignof(F) == 2 && std::is_same_v<decltype(F::__x), unsigned short>);
static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F>);
static_assert(std::is_trivially_default_constructible_v<F>);

#ifdef __CUDA_NO_FP4_CONVERSIONS__
constexpr bool constructors = false;
#else
constexpr bool constructors = true;
#endif
#if defined(__CUDA_NO_FP4_CONVERSIONS__) || defined(__CUDA_NO_FP4_CONVERSION_OPERATORS__)
constexpr bool operators = false;
#else
constexpr bool operators = true;
#endif

template <class T> struct Only {
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator U() const;
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator const U&() const = delete;
};
template <class T> struct Lvalue {
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator U&() const;
};
template <class T> constexpr bool input1 = std::is_constructible_v<F, Only<T>> == constructors &&
                                          std::is_constructible_v<F, Lvalue<T>> == constructors &&
                                          !std::is_convertible_v<T, F>;
template <class T> constexpr bool input2 = std::is_constructible_v<F, Only<T>, Only<T>> == constructors &&
                                          std::is_constructible_v<F, Lvalue<T>, Lvalue<T>> == constructors;
template <class T, class = void> struct Output : std::false_type {};
template <class T> struct Output<T, std::void_t<decltype(&F::operator T)>>
    : std::is_same<decltype(&F::operator T), T (F::*)() const> {};
template <class T> constexpr bool output = Output<T>::value == operators && !std::is_convertible_v<F, T>;

static_assert(input2<__half2> && input2<__nv_bfloat162>);
static_assert(input1<float4> && input1<double4> && input1<double4_16a> && input1<double4_32a>);
static_assert(output<float4>);
static_assert(!Output<double4>::value && !Output<__half2>::value && !std::is_constructible_v<F, Only<float2>>);
