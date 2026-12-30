// SPDX-License-Identifier: Apache-2.0
__device__ int twice(int x);
__device__ int thrice(int x);
template <class T>
__device__ __noinline__ T smaller(T a, T b) { return a < b ? a : b; }  // both sources have the one for int
struct Work {
  char kind;
  double value;
};
__global__ void third(int more, int* out, Work work);
