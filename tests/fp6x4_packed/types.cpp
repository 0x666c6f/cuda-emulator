// SPDX-License-Identifier: Apache-2.0
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp6.h>
#include <type_traits>

#ifdef __CUDA_NO_FP6_CONVERSIONS__
constexpr bool fp6_constructors = false;
#else
constexpr bool fp6_constructors = true;
#endif
#if defined(__CUDA_NO_FP6_CONVERSIONS__) || defined(__CUDA_NO_FP6_CONVERSION_OPERATORS__)
constexpr bool fp6_operators = false;
#else
constexpr bool fp6_operators = true;
#endif

template <class T> struct Only {
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator U() const;
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator const U&() const = delete;
};
template <class T> struct Lvalue {
  template <class U, class = std::enable_if_t<std::is_same_v<U, T>>> operator U&() const;
};
template <class F, class T, class = void> struct Output : std::false_type {};
template <class F, class T>
struct Output<F, T, std::void_t<decltype(&F::operator T)>>
    : std::is_same<decltype(&F::operator T), T (F::*)() const> {};

template <class F> struct CheckFp6x4 {
  static_assert(sizeof(F) == 4 && alignof(F) == 4);
  static_assert(std::is_same_v<decltype(F::__x), __nv_fp6x4_storage_t>);
  static_assert(std::is_same_v<__nv_fp6x4_storage_t, unsigned int>);
  static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F>);
  static_assert(std::is_trivially_default_constructible_v<F>);

  template <class T>
  static constexpr bool input1 = std::is_constructible_v<F, Only<T>> == fp6_constructors &&
                                 std::is_constructible_v<F, Lvalue<T>> == fp6_constructors &&
                                 !std::is_convertible_v<T, F>;
  template <class T>
  static constexpr bool input2 = std::is_constructible_v<F, Only<T>, Only<T>> == fp6_constructors &&
                                 std::is_constructible_v<F, Lvalue<T>, Lvalue<T>> == fp6_constructors;
  template <class T>
  static constexpr bool output = Output<F, T>::value == fp6_operators && !std::is_convertible_v<F, T>;

  static_assert(input2<__half2> && input2<__nv_bfloat162>);
  static_assert(input1<float4> && input1<double4> && input1<double4_16a> && input1<double4_32a>);
  static_assert(output<float4>);
  static_assert(!std::is_constructible_v<F, Only<__half2>> && !std::is_constructible_v<F, Only<__nv_bfloat162>> &&
                !std::is_constructible_v<F, Only<__half2>, Only<__nv_bfloat162>> &&
                !std::is_constructible_v<F, Only<float2>> && !std::is_constructible_v<F, Only<double2>> &&
                !std::is_constructible_v<F, Only<float>> && !std::is_constructible_v<F, Only<double>> &&
                !std::is_constructible_v<F, Only<int>>);
  static_assert(!Output<F, double4>::value && !Output<F, __half2>::value && !Output<F, __nv_bfloat162>::value &&
                !Output<F, float2>::value && !Output<F, double2>::value && !Output<F, bool>::value);
};

template struct CheckFp6x4<__nv_fp6x4_e3m2>;
template struct CheckFp6x4<__nv_fp6x4_e2m3>;
