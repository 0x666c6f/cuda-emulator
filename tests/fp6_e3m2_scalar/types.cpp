// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp6.h>
#include <type_traits>

using F = __nv_fp6_e3m2;
static_assert(sizeof(F) == 1 && alignof(F) == 1 && std::is_same_v<decltype(F::__x), unsigned char>);
static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F>);
static_assert(std::is_trivially_default_constructible_v<F>);

#ifdef __CUDA_NO_FP6_CONVERSIONS__
constexpr bool constructors = false;
#else
constexpr bool constructors = true;
#endif
#if defined(__CUDA_NO_FP6_CONVERSIONS__) || defined(__CUDA_NO_FP6_CONVERSION_OPERATORS__)
constexpr bool operators = false;
#else
constexpr bool operators = true;
#endif

// Exclude conversions through other overloads, including integer promotions.
template <class T> struct Only {
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator U() const;
  // A const-reference overload would bind directly to this deleted conversion.
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator const U&() const = delete;
};
template <class T> struct Lvalue {
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator U&() const;
};
template <class T> constexpr bool input = std::is_constructible_v<F, Only<T>> == constructors &&
                                         std::is_constructible_v<F, Lvalue<T>> == constructors &&
                                         !std::is_convertible_v<T, F>;
template <class T, class = void> struct Output : std::false_type {};
template <class T> struct Output<T, std::void_t<decltype(&F::operator T)>>
    : std::is_same<decltype(&F::operator T), T (F::*)() const> {};
template <class T> constexpr bool output = Output<T>::value == operators && !std::is_convertible_v<F, T>;
template <class... T> constexpr bool both = ((input<T> && output<T>) && ...);
static_assert(both<__half, __nv_bfloat16, float, double, short, int, long, long long,
                   unsigned short, unsigned, unsigned long, unsigned long long>);
static_assert(output<bool> && output<char> && output<signed char> && output<unsigned char>);
static_assert(!std::is_constructible_v<F, Only<char>> && !std::is_constructible_v<F, Only<bool>>);
