// SPDX-License-Identifier: Apache-2.0
// Verify all 143 merged cuda_fp8.h class declarations:
//   Scalar (3 x 29 = 87): __nv_fp8_e4m3, __nv_fp8_e8m0, __nv_fp8_ue5m3
//   Packed x2 (3 x 8 = 24): __nv_fp8x2_e4m3, __nv_fp8x2_e8m0, __nv_fp8x2_ue5m3
//   Packed x4 (4 x 8 = 32): __nv_fp8x4_e4m3, __nv_fp8x4_e8m0, __nv_fp8x4_e5m2, __nv_fp8x4_ue5m3
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp8.h>
#include <type_traits>

#ifdef __CUDA_NO_FP8_CONVERSIONS__
constexpr bool fp8_constructors = false;
#else
constexpr bool fp8_constructors = true;
#endif
#if defined(__CUDA_NO_FP8_CONVERSIONS__) || defined(__CUDA_NO_FP8_CONVERSION_OPERATORS__)
constexpr bool fp8_operators = false;
#else
constexpr bool fp8_operators = true;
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
template <class F, class T, class = void> struct Output : std::false_type {};
template <class F, class T>
struct Output<F, T, std::void_t<decltype(&F::operator T)>>
    : std::is_same<decltype(&F::operator T), T (F::*)() const> {};

// Scalar FP8 classes (29 members each).
template <class F> struct CheckFp8Scalar {
  static_assert(sizeof(F) == 1 && alignof(F) == 1);
  static_assert(std::is_same_v<decltype(F::__x), __nv_fp8_storage_t>);
  static_assert(std::is_same_v<__nv_fp8_storage_t, unsigned char>);
  static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F>);
  static_assert(std::is_trivially_default_constructible_v<F>);

  template <class T>
  static constexpr bool input = std::is_constructible_v<F, Only<T>> == fp8_constructors &&
                                std::is_constructible_v<F, Lvalue<T>> == fp8_constructors &&
                                !std::is_convertible_v<T, F>;
  template <class T>
  static constexpr bool output = Output<F, T>::value == fp8_operators && !std::is_convertible_v<F, T>;
  template <class... T> static constexpr bool both = ((input<T> && output<T>) && ...);

  static_assert(both<__half, __nv_bfloat16, float, double, short, int, long, long long,
                     unsigned short, unsigned, unsigned long, unsigned long long>);
  static_assert(output<bool> && output<char> && output<signed char> && output<unsigned char>);
  static_assert(!std::is_constructible_v<F, Only<char>> && !std::is_constructible_v<F, Only<bool>>);
};

// Packed 2-lane FP8 classes (8 members each).
template <class F> struct CheckFp8x2 {
  static_assert(sizeof(F) == 2 && alignof(F) == 2);
  static_assert(std::is_same_v<decltype(F::__x), __nv_fp8x2_storage_t>);
  static_assert(std::is_same_v<__nv_fp8x2_storage_t, unsigned short>);
  static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F>);
  static_assert(std::is_trivially_default_constructible_v<F>);

  template <class T>
  static constexpr bool input = std::is_constructible_v<F, Only<T>> == fp8_constructors &&
                                std::is_constructible_v<F, Lvalue<T>> == fp8_constructors &&
                                !std::is_convertible_v<T, F>;
  template <class T>
  static constexpr bool output = Output<F, T>::value == fp8_operators && !std::is_convertible_v<F, T>;

  static_assert(input<__half2> && input<__nv_bfloat162> && input<float2> && input<double2>);
  static_assert(output<__half2> && output<__nv_bfloat162> && output<float2>);
  static_assert(!Output<F, double2>::value && !std::is_constructible_v<F, Only<float>>);
};

// Packed 4-lane FP8 classes (8 members each).
template <class F> struct CheckFp8x4 {
  static_assert(sizeof(F) == 4 && alignof(F) == 4);
  static_assert(std::is_same_v<decltype(F::__x), __nv_fp8x4_storage_t>);
  static_assert(std::is_same_v<__nv_fp8x4_storage_t, unsigned int>);
  static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F>);
  static_assert(std::is_trivially_default_constructible_v<F>);

  template <class T>
  static constexpr bool input1 = std::is_constructible_v<F, Only<T>> == fp8_constructors &&
                                 std::is_constructible_v<F, Lvalue<T>> == fp8_constructors &&
                                 !std::is_convertible_v<T, F>;
  template <class T>
  static constexpr bool input2 = std::is_constructible_v<F, Only<T>, Only<T>> == fp8_constructors &&
                                 std::is_constructible_v<F, Lvalue<T>, Lvalue<T>> == fp8_constructors;
  template <class T>
  static constexpr bool output = Output<F, T>::value == fp8_operators && !std::is_convertible_v<F, T>;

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

template struct CheckFp8Scalar<__nv_fp8_e4m3>;
template struct CheckFp8Scalar<__nv_fp8_e8m0>;
template struct CheckFp8Scalar<__nv_fp8_ue5m3>;

template struct CheckFp8x2<__nv_fp8x2_e4m3>;
template struct CheckFp8x2<__nv_fp8x2_e8m0>;
template struct CheckFp8x2<__nv_fp8x2_ue5m3>;

template struct CheckFp8x4<__nv_fp8x4_e4m3>;
template struct CheckFp8x4<__nv_fp8x4_e8m0>;
template struct CheckFp8x4<__nv_fp8x4_e5m2>;
template struct CheckFp8x4<__nv_fp8x4_ue5m3>;
