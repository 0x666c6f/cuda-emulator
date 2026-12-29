// SPDX-License-Identifier: Apache-2.0
// Standalone compile fixture for all 37 merged cuda_fp4.h class declarations
// (29 members of __nv_fp4_e2m1 + 8 members of __nv_fp4x4_e2m1).
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp4.h>
#include <type_traits>

#ifdef __CUDA_NO_FP4_CONVERSIONS__
constexpr bool fp4_constructors = false;
#else
constexpr bool fp4_constructors = true;
#endif
#if defined(__CUDA_NO_FP4_CONVERSIONS__) || defined(__CUDA_NO_FP4_CONVERSION_OPERATORS__)
constexpr bool fp4_operators = false;
#else
constexpr bool fp4_operators = true;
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

// 1. Scalar __nv_fp4_e2m1 (29 public declarations)
namespace check_scalar {
using F = __nv_fp4_e2m1;
static_assert(sizeof(F) == 1 && alignof(F) == 1 && std::is_same_v<decltype(F::__x), __nv_fp4_storage_t>);
static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F> && std::is_trivially_default_constructible_v<F>);

template <class T>
constexpr bool in = std::is_constructible_v<F, Only<T>> == fp4_constructors &&
                    std::is_constructible_v<F, Lvalue<T>> == fp4_constructors && !std::is_convertible_v<T, F>;
template <class T>
constexpr bool out = Output<F, T>::value == fp4_operators && !std::is_convertible_v<F, T>;

static_assert(in<__half> && in<__nv_bfloat16> && in<float> && in<double>);
static_assert(in<unsigned short int> && in<unsigned int> && in<unsigned long int> && in<unsigned long long int>);
static_assert(in<short int> && in<int> && in<long int> && in<long long int>);

static_assert(out<__half> && out<float> && out<__nv_bfloat16> && out<double>);
static_assert(out<unsigned char> && out<unsigned short int> && out<unsigned int> &&
              out<unsigned long int> && out<unsigned long long int>);
static_assert(out<signed char> && out<char> && out<short int> && out<int> &&
              out<long int> && out<long long int> && out<bool>);

static_assert(!std::is_constructible_v<F, Only<bool>> && !std::is_constructible_v<F, Only<char>> &&
              !Output<float2, F>::value);
}  // namespace check_scalar

// 2. Packed 4-lane __nv_fp4x4_e2m1 (8 public declarations)
namespace check_packed4 {
using F = __nv_fp4x4_e2m1;
static_assert(sizeof(F) == 2 && alignof(F) == 2 && std::is_same_v<decltype(F::__x), __nv_fp4x4_storage_t>);
static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F> && std::is_trivially_default_constructible_v<F>);

template <class T>
constexpr bool in1 = std::is_constructible_v<F, Only<T>> == fp4_constructors &&
                     std::is_constructible_v<F, Lvalue<T>> == fp4_constructors && !std::is_convertible_v<T, F>;
template <class T>
constexpr bool in2 = std::is_constructible_v<F, Only<T>, Only<T>> == fp4_constructors &&
                     std::is_constructible_v<F, Lvalue<T>, Lvalue<T>> == fp4_constructors;
template <class T>
constexpr bool out = Output<F, T>::value == fp4_operators && !std::is_convertible_v<F, T>;

static_assert(in2<__half2> && in2<__nv_bfloat162>);
static_assert(in1<float4> && in1<double4> && in1<double4_16a> && in1<double4_32a>);
static_assert(out<float4>);
static_assert(!std::is_constructible_v<F, Only<float2>> && !Output<F, double4>::value && !Output<F, __half2>::value);
}  // namespace check_packed4
