// SPDX-License-Identifier: Apache-2.0
// The kernels of driver.cpp. nvcc 13.5 made module.ptx of them: README.md has the command
#include <cuda_runtime.h>
extern "C" {
__global__ void note(int* trail, char id) { trail[++trail[0]] = id; }
__global__ void give(cudaGraphConditionalHandle h, const unsigned* value) { cudaGraphSetConditional(h, *value); }
__global__ void down(cudaGraphConditionalHandle h, unsigned* left, int* trail, int id) {
  trail[++trail[0]] = id;
  cudaGraphSetConditional(h, --*left);
}
}
