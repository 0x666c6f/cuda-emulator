// nvcc -arch=sm_121 -std=c++17 -O3 device.cu -o device && ./device input.bin > gpu.bin
#include "kernel.cu"

#include "records.h"

int main(int, char** args) {
  unsigned *words, *masks, *out;
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, 0) || cudaMallocManaged(&words, 4 * kThreads) || cudaMallocManaged(&masks, 4 * kThreads) || cudaMallocManaged(&out, 4 * kDeclarations * kThreads)) return 1;
  fprintf(stderr, "%s\n", p.name);
  if (!input(args[1], words, masks)) return 1;
  memset(out, 0xEE, 4 * kDeclarations * kThreads);
  reduce<<<kBlocks, kBlock>>>(words, masks, out);
  if (cudaError_t e = cudaDeviceSynchronize()) return fprintf(stderr, "%s\n", cudaGetErrorString(e)), 1;
  return answers(out) ? 0 : 1;
}
