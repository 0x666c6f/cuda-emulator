// SPDX-License-Identifier: Apache-2.0
// Which function a call takes, by the types of its operands: for nvcc and for the emulator. The answers are compared when it is compiled, and the kernel's when it runs.
#include <cmath>
#include <complex>
#include <type_traits>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LAUNCH(...) (__VA_ARGS__<<<1, 1>>>(to), cudaDeviceSynchronize())
#else
#include "cuda_builtins.h"
#include "device_math64.h"
#define LAUNCH(...) emu::run_grid(1, 32, 0, [&] { __VA_ARGS__(to); })
#endif
#include <cstdio>
extern "C" __device__ double powi(double, int);  // CUDA leaves this to the program

template <class T, class U> constexpr bool same = std::is_same<T, U>::value;
template <class T> __device__ T own(T sin) { return sin + T(1); }  // a name of its own
__global__ void calls(double* to) {
  static_assert(same<decltype(sin(1.f)), float> && same<decltype(sin(1.)), double> && same<decltype(sin(1)), double> && same<decltype(std::sin(1.f)), float> && same<decltype(std::sin(1.)), double>, "one operand");
  static_assert(same<decltype(pow(1.f, 1.f)), float> && same<decltype(pow(1.f, 1.)), double> && same<decltype(pow(1., 1)), double> && same<decltype(std::pow(1., 1.)), double>, "two operands");
  static_assert(same<decltype(fma(1.f, 1.f, 1.f)), float> && same<decltype(fma(1., 1.f, 1.f)), double> && same<decltype(ldexp(1., 1)), double> && same<decltype(ilogb(1.)), int> && same<decltype(llrint(1.)), long long>, "others");
  static_assert(same<decltype(j0(1.)), double> && same<decltype(yn(2, 1.)), double> && same<decltype(sinpi(1.)), double> && same<decltype(rsqrt(1.f)), float> && same<decltype(norm3d(1., 1., 1.)), double>, "CUDA's own");
  if (threadIdx.x) return;
  double y0 = 2, j1 = y0 + 1;  // names of many a variable
  int e;
  to[0] = sin(1.), to[1] = std::sin(1.), to[2] = pow(3, .5), to[3] = std::pow(3., .5), to[4] = exp10(2.), to[5] = own(j1), to[6] = double(sinf(1.f)), to[7] = double(sin(1.f)), to[8] = frexp(6., &e) * e;
  to[9] = powi(y0, 10), to[10] = std::fabs(-2.5), to[11] = std::tgamma(5.), to[12] = double(std::lround(2.5));
}
int main() {
#ifdef __CUDACC__
  double* to;
  cudaMallocManaged(&to, 13 * sizeof(double));
#else
  double to[13];
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
#endif
  LAUNCH(calls);
  for (int i = 0; i < 13; i++) printf("%.17g\n", to[i]);
}
