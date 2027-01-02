// SPDX-License-Identifier: Apache-2.0
// mov.b64 of each PTX constant expression that ptxas 13.5 takes (values.h): prints the expression and the 64 bits
#include <cstdio>
#include <cuda_runtime.h>
#include "values.h"
int main() {
  unsigned long long *d, h[kValues];
  cudaMalloc(&d, sizeof h);
  values<<<1, 1>>>(d);
  const int err = cudaDeviceSynchronize();
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  printf("error %d\n", err);
  for (int i = 0; i < kValues; i++) printf("%016llx %s\n", h[i], kExpressions[i]);
}
