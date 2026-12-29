// nvcc -arch=sm_121 -std=c++17 -O3 device.cu -o device && ./device > answers.bin
#include "kernel.cu"
#include "words.h"

int main() {
  unsigned long long *in, *out;
  int* sum;
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  fprintf(stderr, "%s\n", p.name);
  cudaMallocManaged(&in, kWords * 8);
  cudaMallocManaged(&out, kSlots * kThreads * 8);
  cudaMallocManaged(&sum, 4);
  inputs(in);
  *sum = 0;
  unchanged<<<kBlocks, kBlock>>>(in, out, sum);
  if (cudaError_t e = cudaDeviceSynchronize()) return fprintf(stderr, "%s\n", cudaGetErrorString(e)), 1;
  return written(out, *sum);
}
