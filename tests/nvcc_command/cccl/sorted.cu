// SPDX-License-Identifier: Apache-2.0
// Thrust, CUB, a kernel with a launch, and the functions of <math.h>, in one source of a project
#include "sorted.h"

#include <cuda_runtime.h>
#include <cstdio>

struct Wave {
  __host__ __device__ float operator()(float x) const { return sinf(x) * 0.5f; }
};
__global__ void twice(double* v, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v[i] = exp(v[i]) * 2;
}
static unsigned long long digest(const void* p, size_t n) {
  unsigned long long h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
  return h;
}
template <class T>
static void line(const char* what, const thrust::device_vector<T>& v) {
  thrust::host_vector<T> h = v;
  printf("%s: %016llx, error %d\n", what, digest(h.data(), h.size() * sizeof(T)), cudaGetLastError());
}

int main() {
  std::mt19937 draw(7);
  thrust::host_vector<float> h(20000);
  for (auto& x : h) x = float(draw() % 100000) / 1000 - 50;
  thrust::device_vector<float> d = h;
  thrust::transform(d.begin(), d.end(), d.begin(), Wave());
  line("waves", d);
  thrust::sort(d.begin(), d.end());
  line("sorted", d);
  thrust::device_vector<int> keys(5000), sums(5000);
  thrust::sequence(keys.begin(), keys.end(), 3);
  size_t bytes = 0;
  cub::DeviceScan::ExclusiveSum(nullptr, bytes, keys.data().get(), sums.data().get(), 5000);
  thrust::device_vector<char> room(bytes);
  cub::DeviceScan::ExclusiveSum(room.data().get(), bytes, keys.data().get(), sums.data().get(), 5000);
  line("sums", sums);
  printf("total %d\n", thrust::reduce(sums.begin(), sums.end(), 0, thrust::maximum<int>()));
  thrust::device_vector<double> e(1000);
  thrust::sequence(e.begin(), e.end(), -5.0, 0.01);
  twice<<<4, 64>>>(e.data().get(), 1000);
  line("twice", e);
}
