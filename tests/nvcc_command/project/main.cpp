// SPDX-License-Identifier: Apache-2.0
// Host code that asks the runtime
#include <cuda_runtime.h>

#include "project.h"

int main() {
  puts(NAMES);
#if defined(__CUDA_RUNTIME_H__) && defined(__DRIVER_TYPES_H__)  // as helper files ask
  int threads = 0, devices = 0;
  cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerBlock, 0);
  cudaGetDeviceCount(&devices);
  cudaDeviceProp p;
  const int wrong = cudaGetDeviceProperties(&p, 7), last = cudaGetLastError();
  printf("%d threads, devices %d, error %d %d: %s\n", threads, devices, wrong, last, cudaGetErrorString(cudaError_t(last)));
#endif
  kernels();
  limits();
  histogram();
  numbers();
}
