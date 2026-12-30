// SPDX-License-Identifier: Apache-2.0
// The types of the functions: _Float128 where the compiler has it, and on x86-64 __float128 as well. Both have the same words.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#endif
#include <crt/device_fp128_functions.h>
#include <crt/device_fp128_functions.h>  // twice is once
#include <cstdio>
#include <cstring>
#include <type_traits>

template <class T> __global__ void one(unsigned long long* to) {
  static_assert(std::is_same<decltype(__nv_fp128_exp(T(1))), T>::value && std::is_same<decltype(__nv_fp128_pow(T(1), T(2))), T>::value && std::is_same<decltype(__nv_fp128_ilogb(T(1))), int>::value, "the results");
  if (threadIdx.x) return;
  T x = __nv_fp128_exp(T(1)), whole;
  int e;
  x = __nv_fp128_sqrt(__nv_fp128_fma(x, x, __nv_fp128_modf(T(2.75), &whole))) + whole + __nv_fp128_frexp(T(12), &e) + T(e);
  memcpy(to, &x, sizeof x);
}
template <class T> int check(const char* name) {
#ifdef __CUDACC__
  unsigned long long* to;
  cudaMallocManaged(&to, 16);
  one<T><<<1, 1>>>(to);
  cudaDeviceSynchronize();
#else
  unsigned long long to[2] = {};
  emu::run_grid(1, 32, 0, [&] { one<T>(to); });
#endif
  // sqrt(e * e + 3 / 4) + 2 + 3 / 4 + 4, on a GB10 and in exact arithmetic
  const bool right = to[1] == 0x4002334afb713bb1ull && to[0] == 0x221e125e17bc5d43ull;
  printf("%s %016llx%016llx %s\n", name, to[1], to[0], right ? "as it should be" : "WRONG");
  return right ? 0 : 1;
}
int main() {
#ifndef __CUDACC__
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
#endif
  int wrong = 0;
#ifdef __FLOAT128_C_SPELLING_ENABLED__
  wrong += check<_Float128>("_Float128");
#endif
#ifdef __FLOAT128_CPP_SPELLING_ENABLED__
  wrong += check<__float128>("__float128");
#endif
  return wrong;
}
