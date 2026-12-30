// SPDX-License-Identifier: Apache-2.0
// Launches, variables of the device, `extern __shared__`, inline PTX, and the limit of shared memory of a kernel
#include "device.h"

__constant__ int factor[4];
__device__ int calls;
extern __shared__ int room[];

template <class T, int N>
__global__ void scale(T* out, const T* in, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = in[i] * T(N) + T(factor[i & 3]);
  if (threadIdx.x == 0) atomicAdd(&calls, 1);
}
__global__ void reversed(unsigned* out, int n) {
  room[threadIdx.x] = threadIdx.x * 7 + blockIdx.x;
  __syncthreads();
  unsigned bits;
  asm("brev.b32 %0, %1;" : "=r"(bits) : "r"(room[n - 1 - threadIdx.x]));
  out[blockIdx.x * n + threadIdx.x] = bits;
}
template <class T>
__global__ void last(T* out, int words) {  // writes the last word of its shared memory
  if (threadIdx.x == 0) room[words - 1] = words;
  __syncthreads();
  if (threadIdx.x == 1) *out = T(room[words - 1]);
}

void kernels() {
  const int values[] = {5, -6, 7, 8};
  cudaMemcpyToSymbol(factor, values, sizeof values);
  std::vector<int> whole(10001);
  std::vector<double> real(777);
  for (size_t i = 0; i < whole.size(); i++) whole[i] = int(i * 2654435761u);
  for (size_t i = 0; i < real.size(); i++) real[i] = (double(i) - 300) / 7;
  Array<int> a(whole), b(whole.size());
  Array<double> c(real), d(real.size());
  for (int i = 0; i < TIMES; i++) scale<int, 3><<<4, 128>>>(b.at, a.at, a.n);
  line("whole", b.host(), cudaGetLastError());
  scale<double, -2><<<dim3(3), 33>>>(d.at, c.at, int(d.n));
  line("real", d.host(), cudaGetLastError());
  int counted = 0;
  cudaMemcpyFromSymbol(&counted, calls, sizeof counted);
  printf("blocks %d\n", counted);
  Array<unsigned> e(6 * 96);
  reversed<<<6, 96, 96 * sizeof(int)>>>(e.at, 96);
  line("reversed", e.host(), cudaGetLastError());
}

void limits() {
  Array<float> out(1);
  const auto one = [&](const char* what, int bytes) {
    cudaMemset(out.at, 0, sizeof(float));
    last<float><<<1, 32, bytes>>>(out.at, bytes / 4);
    const int error = cudaGetLastError();
    printf("%s, %d bytes: %g, error %d\n", what, bytes, out.host()[0], error);
  };
  one("at first", 49152);
  one("at first", 49156);
  for (int limit : {1000, 60000, 101376, 0}) {
    cudaFuncSetAttribute(last<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    char what[32];
    snprintf(what, sizeof what, "limit %d", limit);
    for (int bytes : {500, 1000, 1004, 49152, 49156, 60000, 60004, 101376, 101380}) one(what, bytes);
  }
  cudaFuncSetAttribute(last<int>, cudaFuncAttributeMaxDynamicSharedMemorySize, 70000);
  Array<int> other(1);
  last<int><<<1, 32, 70000>>>(other.at, 17500);
  printf("another type: %d, error %d\n", other.host()[0], cudaGetLastError());
  last<<<1, 32, 40000>>>(other.at, 10000);  // the type from the argument
  printf("a type that is not named: %d, error %d\n", other.host()[0], cudaGetLastError());
}
