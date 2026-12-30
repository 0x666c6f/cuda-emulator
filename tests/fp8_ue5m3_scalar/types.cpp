// SPDX-License-Identifier: Apache-2.0
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp8.h>
#include <type_traits>

using F = __nv_fp8_ue5m3;
static_assert(sizeof(F) == 1 && alignof(F) == 1);
static_assert(std::is_same_v<decltype(F::__x), __nv_fp8_storage_t>);
static_assert(std::is_same_v<__nv_fp8_storage_t, unsigned char>);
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

static_assert(input<__half> && input<__nv_bfloat16> && input<float> && input<double>);
static_assert(input<unsigned short int> && input<unsigned int> &&
              input<unsigned long int> && input<unsigned long long int>);
static_assert(input<short int> && input<int> && input<long int> && input<long long int>);

static_assert(output<float> && output<__nv_bfloat16> && output<double> && output<__half>);
static_assert(output<unsigned char> && output<unsigned short int> && output<unsigned int> &&
              output<unsigned long int> && output<unsigned long long int>);
static_assert(output<signed char> && output<char> && output<short int> && output<int> &&
              output<long int> && output<long long int> && output<bool>);

static_assert(!std::is_constructible_v<F, Only<bool>> && !std::is_constructible_v<F, Only<char>> &&
              !std::is_constructible_v<F, Only<signed char>> && !std::is_constructible_v<F, Only<unsigned char>> &&
              !std::is_constructible_v<F, Only<float2>> && !std::is_constructible_v<F, Only<__half2>>);
static_assert(!Output<float2>::value && !Output<__half2>::value && !Output<__nv_bfloat162>::value);
