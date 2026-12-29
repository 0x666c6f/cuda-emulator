// SPDX-License-Identifier: Apache-2.0
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp8.h>
#include <type_traits>

using F = __nv_fp8x2_ue5m3;
static_assert(sizeof(F) == 2 && alignof(F) == 2);
static_assert(std::is_same_v<decltype(F::__x), __nv_fp8x2_storage_t>);
static_assert(std::is_same_v<__nv_fp8x2_storage_t, unsigned short>);
static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F>);
static_assert(std::is_trivially_default_constructible_v<F>);

#ifdef __CUDA_NO_FP8_CONVERSIONS__
constexpr bool constructors = false;
#else
constexpr bool constructors = true;
#endif
#if defined(__CUDA_NO_FP8_CONVERSIONS__) || defined(__CUDA_NO_FP8_CONVERSION_OPERATORS__)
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
template <class T>
constexpr bool input = std::is_constructible_v<F, Only<T>> == constructors &&
                       std::is_constructible_v<F, Lvalue<T>> == constructors &&
                       !std::is_convertible_v<T, F>;

template <class T, class = void> struct Output : std::false_type {};
template <class T>
struct Output<T, std::void_t<decltype(&F::operator T)>>
    : std::is_same<decltype(&F::operator T), T (F::*)() const> {};
template <class T>
constexpr bool output = Output<T>::value == operators && !std::is_convertible_v<F, T>;

static_assert(input<__half2> && input<__nv_bfloat162> && input<float2> && input<double2>);
static_assert(output<__nv_bfloat162> && output<float2> && output<__half2>);
static_assert(!std::is_constructible_v<F, Only<float>> && !std::is_constructible_v<F, Only<double>> &&
              !std::is_constructible_v<F, Only<float4>> && !std::is_constructible_v<F, Only<__half>> &&
              !Output<double2>::value && !Output<float4>::value && !Output<bool>::value);
