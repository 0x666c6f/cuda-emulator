// nvcc -arch=sm_121 -std=c++17 -O3 device.cu -o device && ./device > gpu.bin
#include "kernel.cu"

#include "records.h"

int main() {
  unsigned char *in, *out, *host = new unsigned char[16 * kThreads];
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, 0) || cudaMalloc(&in, 16 * kThreads) || cudaMalloc(&out, 16 * kThreads)) return 1;
  fprintf(stderr, "%s\n", p.name);
  bool ok = head();
  uint32_t number = 0;
#define RUN(T, n, bytes)                                                                                              \
  inputs(host, n, bytes);                                                                                             \
  cudaMemcpy(in, host, 16 * kThreads, cudaMemcpyHostToDevice);                                                        \
  cudaMemset(out, 0xEE, 16 * kThreads);                                                                               \
  load_##T<<<kBlocks, kBlock>>>(reinterpret_cast<const types::T##_t*>(in), reinterpret_cast<types::T##_t*>(out));     \
  if (cudaError_t e = cudaDeviceSynchronize()) return fprintf(stderr, #T ": %s\n", cudaGetErrorString(e)), 1;         \
  if (cudaMemcpy(host, out, 16 * kThreads, cudaMemcpyDeviceToHost)) return 1;                                         \
  ok = ok && record(#T, number++, sizeof(types::T##_t), host);
  TYPES(RUN)
  return ok && end() ? 0 : 1;
}
