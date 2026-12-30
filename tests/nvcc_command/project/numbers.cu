// SPDX-License-Identifier: Apache-2.0
// The functions of <math.h> on the device, with its bits, and functions that both sides call
#include <cmath>

#include "device.h"

template <class T>
__host__ __device__ T poly(T x) { return (x * T(0.25) + T(1)) * x - T(3); }

template <class T>
__global__ void all(T* out, const T* in, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const T x = in[i];
  T* to = out + 8 * i;
  to[0] = sin(x), to[1] = exp(x), to[2] = std::log(x), to[3] = sqrt(x), to[4] = pow(x, T(1.5)), to[5] = poly(x), to[6] = tanh(x), to[7] = T(1) / x;
}

static int grid_of(size_t n) { return int(n + 63) / 64; }
template <class T>
void one(const char* what) {
  std::vector<T> v{T(0), T(-0.0), T(1), T(-1), T(INFINITY), T(-INFINITY), T(1e-40), T(1e30)};
  for (int i = 0; i < 1000; i++) v.push_back(T((i - 300) * 0.0371));
  Array<T> in(v), out(8 * v.size());
  all<<<grid_of(v.size()), 64>>>(out.at, in.at, int(v.size()));
  auto got = out.host();
  for (auto& x : got)
    if (x != x) x = T(NAN);  // host code: one NaN for all
  line(what, got, cudaGetLastError());
}
void numbers() {
  one<float>("float");
  one<double>("double");
  printf("poly %g\n", poly(2.0));
}
