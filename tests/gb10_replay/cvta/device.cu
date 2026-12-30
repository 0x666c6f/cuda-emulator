// nvcc -arch=sm_121 -std=c++17 -O3 device.cu -o device && ./device > gpu.bin
#include "kernel.cu"

#include "records.h"

int main() {
  unsigned long long *offsets, *bases;
  const size_t a = sizeof *offsets * OBJECTS * COLUMNS * kMost, b = sizeof *bases * OBJECTS * 8;
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, 0) || cudaMallocManaged(&offsets, a) || cudaMallocManaged(&bases, b)) return 1;
  fprintf(stderr, "%s\n", p.name);
  int number = 0;
  for (const Launch& l : kLaunches) {
    memset(offsets, 0xEE, a), memset(bases, 0xEE, b);
    if (l.variables) with_variables<<<l.blocks, l.block, l.bytes>>>(offsets, bases, l.bytes);
    else without_variables<<<l.blocks, l.block, l.bytes>>>(offsets, bases, l.bytes);
    if (cudaError_t e = cudaDeviceSynchronize()) return fprintf(stderr, "%s\n", cudaGetErrorString(e)), 1;
    if (!record(number++, l, offsets, bases)) return 1;
  }
  return fflush(stdout) != 0;
}
